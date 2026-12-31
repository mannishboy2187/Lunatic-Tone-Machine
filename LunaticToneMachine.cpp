/*
  ==============================================================================
    LunaticToneMachine.cpp — MK VII Analog Realism Edition (150W 6550A UL / 150W Pentode / 100W 6L6GC)
    Single-File Consolidated JUCE Audio Plugin (VST3 / AU / Standalone)

    Architecture (Authentic 150W S■■■■ S■■■■■ S■■■■■ #007 Topology):
      - 2U Top Rack  : LUNATIC TONE MACHINE (SSS #007)
                       (Adaptive 4x/2x/1x OS -> ~176.4 / 192 kHz Core)
                       [Preamp OS]  Switchable JFET Boost -> High-B+ 12AX7 V1a
                                    (Newton-Raphson ZDF + ADAA-1) -> Click-Free
                                    Charge-Preserving 6-Node MNA Passive Tone Stack
                                    (Rock/Crescent/Apollo/PAB/Shine) -> 12AX7 V1b
                                    + 220k LNFB -> 1M//33pF Shimmer -> 11-Step
                                    TPT High & Low Filters
                       [1x Inter]   Authentic Pre-Power 64-Stage Dispersive Tube
                                    Spring Reverb (Idle-Skipped when Dry)
                       [Power OS]   Master -> LTP Phase Inverter -> 12BH7/12AU7
                                    Dual Cathode Follower Driver -> Ultra-Stiff
                                    Sprague B+1..B+4 Ladder -> Strictly Bounded
                                    ADAA-1 150W Quad 6550A UL Push-Pull ->
                                    Jiles-Atherton 150W OT Hysteresis + Reactive
                                    4x12 Speaker GNFB (Presence) -> 8Hz DC Blocker
      - 1U Companion : LUNALATOR (Series Tube Loop & Level Interface)
                       (Input Trim -12..+12 dB + Phase-Coherent Dual-Mic
                        SM57/R121 4x12 EVM12L Dynamic Cab Sim + Master Output)
  ==============================================================================
*/

#if __has_include(<JuceHeader.h>)
    #include <JuceHeader.h>
#else
    #include <juce_audio_processors/juce_audio_processors.h>
    #include <juce_dsp/juce_dsp.h>
    #include <juce_gui_basics/juce_gui_basics.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

// =============================================================================
// 1. VERSION-SAFE JUCE COMPATIBILITY HELPERS
// =============================================================================
namespace LunaticCompat
{
inline juce::Font makeFont(float sizePx, bool bold = false)
{
#if defined(JUCE_MAJOR_VERSION) && (JUCE_MAJOR_VERSION >= 8)
    auto opts = juce::FontOptions(sizePx);
    if (bold)
        opts = opts.withStyle("Bold");
    return juce::Font(opts);
#else
    return juce::Font(sizePx, bold ? juce::Font::bold : juce::Font::plain);
#endif
}

inline auto makeParamID(const char* id)
{
#if defined(JUCE_MAJOR_VERSION) && (JUCE_MAJOR_VERSION >= 7)
    return juce::ParameterID { id, 1 };
#else
    return juce::String(id);
#endif
}
} // namespace LunaticCompat

// =============================================================================
// 2. DSP ENGINE (ZERO-ALLOCATION, REAL-TIME SAFE — MK VII TRIPLE-TOPOLOGY EDITION)
// =============================================================================
namespace LunaticDSP
{
constexpr double kPi  = 3.14159265358979323846;
constexpr double kLn2 = 0.69314718055994530942;
constexpr float  kInputRefCalibGain = 2.8183829f; // +9.0 dB Hi-Z DI reference calibration (+12.2 dBu = 0 dBFS)

inline double flushDenormal(double x) noexcept
{
    return (std::fabs(x) < 1.0e-18) ? 0.0 : x;
}

inline float flushDenormalF(float x) noexcept
{
    return (std::fabs(x) < 1.0e-18f) ? 0.0f : x;
}

inline double timeConstantToAlpha(double tauSeconds, double sampleRate) noexcept
{
    return 1.0 - std::exp(-1.0 / std::max(1.0, tauSeconds * sampleRate));
}

// Emergency-only safety ceiling (leaves 0..0.94 completely untouched for full 150W transient attack)
inline float transparentCeiling(float x) noexcept
{
    if (!std::isfinite(x))
        return 0.0f;

    constexpr float thresh = 0.94f;
    constexpr float limit  = 0.992f;
    const float ax = std::fabs(x);
    if (ax <= thresh)
        return x;

    const float excess = (ax - thresh) / (limit - thresh);
    const float shaped = thresh + (limit - thresh) * std::tanh(excess);
    return std::copysign(shaped, x);
}

// 1st-Order Antiderivative Anti-Aliased tanh (overflow-safe log(cosh(x)), primed)
struct AdaaTanh
{
    double xPrev  = 0.0;
    double f1Prev = 0.0;
    bool   primed = false;

    void reset() noexcept
    {
        xPrev  = 0.0;
        f1Prev = 0.0;
        primed = false;
    }

    static inline double antideriv(double x) noexcept
    {
        if (!std::isfinite(x))
            return 0.0;
        const double ax = std::fabs(x);
        return ax + std::log1p(std::exp(-2.0 * ax)) - kLn2;
    }

    inline float process(double x) noexcept
    {
        if (!std::isfinite(x))
            x = 0.0;
        const double f1 = antideriv(x);
        if (!primed)
        {
            primed = true;
            xPrev  = x;
            f1Prev = f1;
            return static_cast<float>(std::tanh(x));
        }

        const double dx = x - xPrev;
        const double y  = (std::fabs(dx) > 1.0e-4)
                            ? (f1 - f1Prev) / dx
                            : std::tanh(0.5 * (x + xPrev));

        xPrev  = x;
        f1Prev = f1;
        return static_cast<float>(y);
    }
};

// High-Linearity C2-Smooth Linear-to-Tanh Beam Tetrode Clipper with Exact 1st-Order ADAA
// Stays dead-linear up to |x| <= kneeT, then bends with C2 continuity into saturation.
// Supports click-free morphing of kneeT (e.g., UL t=0.48 <-> Pentode t=0.16).
struct AdaaLinearKnee
{
    double xPrev  = 0.0;
    double f1Prev = 0.0;
    double tPrev  = 0.45;
    bool   primed = false;

    void reset() noexcept
    {
        xPrev  = 0.0;
        f1Prev = 0.0;
        tPrev  = 0.45;
        primed = false;
    }

    static inline double eval(double x, double t) noexcept
    {
        if (!std::isfinite(x))
            return 0.0;
        const double ax = std::fabs(x);
        if (ax <= t)
            return x;
        const double s = std::max(0.05, 1.0 - t);
        const double u = (ax - t) / s;
        return std::copysign(t + s * std::tanh(u), x);
    }

    static inline double antideriv(double x, double t) noexcept
    {
        if (!std::isfinite(x))
            return 0.0;
        const double ax = std::fabs(x);
        if (ax <= t)
            return 0.5 * ax * ax;
        const double s = std::max(0.05, 1.0 - t);
        const double u = (ax - t) / s;
        const double lc = u + std::log1p(std::exp(-2.0 * u)) - kLn2;
        return 0.5 * t * t + t * (ax - t) + s * s * lc;
    }

    inline float process(double x, double kneeT) noexcept
    {
        if (!std::isfinite(x))
            x = 0.0;
        const double t  = std::clamp(kneeT, 0.0, 0.85);
        const double f1 = antideriv(x, t);
        if (!primed)
        {
            primed = true;
            xPrev  = x;
            f1Prev = f1;
            tPrev  = t;
            return static_cast<float>(eval(x, t));
        }

        // Exact re-evaluation of F(xPrev) during live UL <-> Pentode morph prevents division spikes
        const double fPrevRef = (std::fabs(t - tPrev) > 1.0e-7) ? antideriv(xPrev, t) : f1Prev;
        const double dx = x - xPrev;
        const double y  = (std::fabs(dx) > 1.0e-4)
                            ? (f1 - fPrevRef) / dx
                            : eval(0.5 * (x + xPrev), t);

        xPrev  = x;
        f1Prev = f1;
        tPrev  = t;
        return static_cast<float>(y);
    }
};

// Zero-Zipper TPT 1-Pole Lowpass / Highpass Filter
class TptOnePole
{
public:
    void prepare(double sampleRate, double fc, bool isHighPass = false, double smoothTau = 0.006) noexcept
    {
        fs = std::max(8000.0, sampleRate);
        hp = isHighPass;
        smoothAlpha = timeConstantToAlpha(smoothTau, fs);
        setCutoff(fc, true);
        reset();
    }

    void reset() noexcept    { state = 0.0; }
    void sanitize() noexcept { state = flushDenormal(state); }

    void setCutoff(double fc, bool snap = false) noexcept
    {
        const double f = std::clamp(fc, 5.0, fs * 0.44);
        const double k = std::tan(std::min(kPi * f / fs, 1.45));
        tG = k / (1.0 + k);
        if (snap)
            g = tG;
    }

    inline float process(float in) noexcept
    {
        if (!std::isfinite(in))
            in = 0.0f;
        g += smoothAlpha * (tG - g);
        const double x  = static_cast<double>(in);
        const double v  = (x - state) * g;
        const double lp = v + state;
        state = lp + v;
        return static_cast<float>(hp ? (x - lp) : lp);
    }

private:
    double fs          = 192000.0;
    double smoothAlpha = 0.001;
    double g           = 0.1;
    double tG          = 0.1;
    double state       = 0.0;
    bool   hp          = false;
};

// Zero-Zipper Cytomic TPT SVF (LowPass / HighPass / Bell / LowShelf / HighShelf)
class CytomicSVF
{
public:
    enum class Mode { Bypass, LowPass, HighPass, Bell, LowShelf, HighShelf };

    void prepare(double sampleRate, double smoothTau = 0.006) noexcept
    {
        fs = std::max(8000.0, sampleRate);
        smoothAlpha = timeConstantToAlpha(smoothTau, fs);
        reset();
    }

    void reset() noexcept    { ic1 = ic2 = 0.0; }
    void sanitize() noexcept
    {
        ic1 = flushDenormal(ic1);
        ic2 = flushDenormal(ic2);
    }

    void setTarget(Mode mode, double freqHz, double q, double gainDb = 0.0, bool snap = false) noexcept
    {
        const double fc = std::clamp(freqHz, 12.0, fs * 0.44);
        const double g0 = std::tan(std::min(kPi * fc / fs, 1.45));
        const double k0 = 1.0 / std::max(0.15, q);

        if (mode == Mode::Bypass
            || ((mode == Mode::Bell || mode == Mode::LowShelf || mode == Mode::HighShelf) && std::fabs(gainDb) < 0.01))
        {
            tG  = g0;
            tK  = k0;
            tM0 = 1.0; tM1 = 0.0; tM2 = 0.0;
        }
        else if (mode == Mode::LowPass)
        {
            tG  = g0;
            tK  = k0;
            tM0 = 0.0; tM1 = 0.0; tM2 = 1.0;
        }
        else if (mode == Mode::HighPass)
        {
            tG  = g0;
            tK  = k0;
            tM0 = 1.0; tM1 = -k0; tM2 = -1.0;
        }
        else
        {
            const double A = std::pow(10.0, std::clamp(gainDb, -36.0, 36.0) / 40.0);
            if (mode == Mode::Bell)
            {
                tG  = g0;
                tK  = k0 / A;
                tM0 = 1.0;
                tM1 = tK * (A * A - 1.0);
                tM2 = 0.0;
            }
            else if (mode == Mode::LowShelf)
            {
                tG  = g0 / std::sqrt(A);
                tK  = k0;
                tM0 = 1.0;
                tM1 = tK * (A - 1.0);
                tM2 = A * A - 1.0;
            }
            else // HighShelf
            {
                tG  = g0 * std::sqrt(A);
                tK  = k0;
                tM0 = A * A;
                tM1 = tK * (1.0 - A) * A;
                tM2 = 1.0 - A * A;
            }
        }

        if (snap)
        {
            g  = tG;  k  = tK;
            m0 = tM0; m1 = tM1; m2 = tM2;
        }
    }

    inline float process(float in) noexcept
    {
        if (!std::isfinite(in))
            in = 0.0f;
        g  += smoothAlpha * (tG  - g);
        k  += smoothAlpha * (tK  - k);
        m0 += smoothAlpha * (tM0 - m0);
        m1 += smoothAlpha * (tM1 - m1);
        m2 += smoothAlpha * (tM2 - m2);

        const double v0 = static_cast<double>(in);
        const double a1 = 1.0 / (1.0 + g * (g + k));
        const double a2 = g * a1;
        const double a3 = g * a2;

        const double v3 = v0 - ic2;
        const double v1 = a1 * ic1 + a2 * v3;
        const double v2 = ic2 + a2 * ic1 + a3 * v3;
        ic1 = 2.0 * v1 - ic1;
        ic2 = 2.0 * v2 - ic2;

        return static_cast<float>(m0 * v0 + m1 * v1 + m2 * v2);
    }

private:
    double fs = 192000.0;
    double smoothAlpha = 0.001;
    double g = 0.05, k = 1.0, m0 = 1.0, m1 = 0.0, m2 = 0.0;
    double tG = 0.05, tK = 1.0, tM0 = 1.0, tM1 = 0.0, tM2 = 0.0;
    double ic1 = 0.0, ic2 = 0.0;
};

struct OnePoleSmooth
{
    float current = 0.0f;
    float target  = 0.0f;
    float coeff   = 0.995f;

    void prepare(double sampleRate, double timeConstSec) noexcept
    {
        const double denom = std::max(1.0, sampleRate * timeConstSec);
        coeff = static_cast<float>(std::exp(-1.0 / denom));
    }

    void setImmediate(float v) noexcept { current = target = v; }
    void setTarget(float v) noexcept    { target = v; }

    inline float next() noexcept
    {
        current = target + coeff * (current - target);
        return current;
    }
};

// Exact 6-Node Interactive Passive RC Tone Stack (MK VI Authentic MNA Rebuild):
// - FULL (Rock): Classic ~445 Hz mid-notch contour (100k / 330pF / 0.047uF / 0.022uF)
// - HALF (PAB) : True physical MNA Mid/Bass Ground-Lift (Gmi -> 1/22M Ohm inside matrix!)
// - CRESCENT (Jazz): Physical capacitor/slope shift moving passive mid-notch down to ~250 Hz!
// - APOLLO (Deep): Expands tone stack caps (470pF / 0.082uF / 0.039uF) for rich chest bloom
class MnaToneStack
{
public:
    void prepare(double sampleRate) noexcept
    {
        fs = std::max(16000.0, sampleRate);
        ctrlInterval = std::max(8, static_cast<int>(std::round(fs / 6000.0)));
        ctrlAlpha = 1.0 - std::exp(-static_cast<double>(ctrlInterval) / std::max(1.0, 0.008 * fs));
        reset();
        update(0.55, 0.50, 0.55, false, false, false, true);
    }

    void reset() noexcept
    {
        sc1 = sc2 = sc3 = 0.0;
        ctrlCounter = 0;
    }

    void sanitize() noexcept
    {
        sc1 = flushDenormal(sc1);
        sc2 = flushDenormal(sc2);
        sc3 = flushDenormal(sc3);
    }

    void update(double trebleNorm, double midNorm, double bassNorm,
                bool apollo, bool pab, bool crescent, bool snap = false) noexcept
    {
        tT   = std::clamp(trebleNorm, 0.0, 1.0);
        tM   = std::clamp(midNorm,    0.0, 1.0);
        tB   = std::clamp(bassNorm,   0.0, 1.0);
        tPab = pab ? 1.0 : 0.0;

        // Authentic RC topology values:
        // CRESCENT (Jazz) physically shifts the passive RC mid-notch from ~445 Hz down to ~245 Hz
        tR1 = crescent ? 150000.0 : 100000.0;
        tC1 = apollo   ? 470.0e-12 : (crescent ? 390.0e-12 : 330.0e-12);
        tC2 = crescent ? (apollo ? 0.120e-6 : 0.100e-6) : (apollo ? 0.082e-6 : 0.047e-6);
        tC3 = crescent ? (apollo ? 0.100e-6 : 0.082e-6) : (apollo ? 0.039e-6 : 0.022e-6);

        if (snap)
        {
            cT = tT; cM = tM; cB = tB; cPab = tPab;
            cR1 = tR1; cC1 = tC1; cC2 = tC2; cC3 = tC3;
            recomputeMatrix(false);
            isSettled = true;
            ctrlCounter = 0;
        }
        else
        {
            isSettled = false;
        }
    }

    inline float process(float in) noexcept
    {
        if (!isSettled)
        {
            if (++ctrlCounter >= ctrlInterval)
            {
                ctrlCounter = 0;
                cT   += ctrlAlpha * (tT   - cT);
                cM   += ctrlAlpha * (tM   - cM);
                cB   += ctrlAlpha * (tB   - cB);
                cPab += ctrlAlpha * (tPab - cPab);
                cR1  += ctrlAlpha * (tR1  - cR1);
                cC1  += ctrlAlpha * (tC1  - cC1);
                cC2  += ctrlAlpha * (tC2  - cC2);
                cC3  += ctrlAlpha * (tC3  - cC3);

                const double err = std::fabs(tT - cT) + std::fabs(tM - cM) + std::fabs(tB - cB)
                                 + std::fabs(tPab - cPab)
                                 + std::fabs(tR1 - cR1) / 100000.0
                                 + std::fabs(tC1 - cC1) / 330.0e-12
                                 + std::fabs(tC2 - cC2) / 0.047e-6
                                 + std::fabs(tC3 - cC3) / 0.022e-6;
                if (err < 1.0e-4)
                {
                    cT = tT; cM = tM; cB = tB; cPab = tPab;
                    cR1 = tR1; cC1 = tC1; cC2 = tC2; cC3 = tC3;
                    isSettled = true;
                }
                recomputeMatrix(true);
            }
        }

        const double x   = std::isfinite(in) ? static_cast<double>(in) : 0.0;
        const double vc1 = K[0][0] * x + K[0][1] * sc1 + K[0][2] * sc2 + K[0][3] * sc3;
        const double vc2 = K[1][0] * x + K[1][1] * sc1 + K[1][2] * sc2 + K[1][3] * sc3;
        const double vc3 = K[2][0] * x + K[2][1] * sc1 + K[2][2] * sc2 + K[2][3] * sc3;
        const double vo  = K[3][0] * x + K[3][1] * sc1 + K[3][2] * sc2 + K[3][3] * sc3;

        sc1 = 2.0 * Gc1 * vc1 - sc1;
        sc2 = 2.0 * Gc2 * vc2 - sc2;
        sc3 = 2.0 * Gc3 * vc3 - sc3;

        // Unity-calibrated passive insertion loss recovery (~3.15x normal; slightly tamed under full MNA ground-lift
        // so PAB delivers an authentic musical ~+6 dB mid-forward boost without swamping V1b)
        const double gainRec = 3.15 - 0.85 * cPab;
        return static_cast<float>(vo * gainRec);
    }

private:
    void recomputeMatrix(bool preserveCapVoltage) noexcept
    {
        const double oldGc1 = Gc1, oldGc2 = Gc2, oldGc3 = Gc3;

        const double t = std::pow(std::clamp(cT, 0.0, 1.0), 1.15);
        const double m = std::pow(std::clamp(cM, 0.0, 1.0), 1.15);
        const double l = std::pow(std::clamp(cB, 0.0, 1.0), 2.25);

        const double Rs  = 38000.0;
        const double Rt  = 250000.0;
        const double Rb  = 250000.0;
        const double Rm  = 100000.0;
        const double RL  = 1000000.0;

        const double Rtt = (1.0 - t) * Rt + 250.0;
        const double Rtb = t * Rt + 250.0;
        const double Rba = l * Rb + 500.0;
        const double Rmi = m * Rm + 500.0;

        const double Gs  = 1.0 / Rs;
        Gc1 = 2.0 * cC1 * fs;
        Gc2 = 2.0 * cC2 * fs;
        Gc3 = 2.0 * cC3 * fs;

        if (preserveCapVoltage && oldGc1 > 0.0 && oldGc2 > 0.0 && oldGc3 > 0.0)
        {
            sc1 *= (Gc1 / oldGc1);
            sc2 *= (Gc2 / oldGc2);
            sc3 *= (Gc3 / oldGc3);
        }

        const double G1  = 1.0 / cR1;
        const double Gtt = 1.0 / Rtt;
        const double Gtb = 1.0 / Rtb;
        const double GL  = 1.0 / RL;
        const double Gba = 1.0 / Rba;
        // True physical PAB (Preamp Boost): smoothly lifts the tone stack ground leg (node 5) toward 22M Ohm!
        const double Gmi = (1.0 / Rmi) * std::pow(1.0e-4, std::clamp(cPab, 0.0, 1.0));

        double G[6][6] {};
        auto stamp = [&G](int p, int q, double gVal)
        {
            G[p][p] += gVal; G[q][q] += gVal;
            G[p][q] -= gVal; G[q][p] -= gVal;
        };

        G[0][0] += Gs;
        stamp(0, 1, G1);
        stamp(0, 2, Gc1);
        stamp(1, 4, Gc2);
        stamp(1, 5, Gc3);
        stamp(2, 3, Gtt);
        stamp(3, 4, Gtb);
        G[3][3] += GL;
        stamp(4, 5, Gba);
        G[5][5] += Gmi;

        double M[6][6] {};
        for (int i = 0; i < 6; ++i)
            M[i][i] = 1.0;

        for (int col = 0; col < 6; ++col)
        {
            int pivot = col;
            double maxAbs = std::fabs(G[col][col]);
            for (int r = col + 1; r < 6; ++r)
            {
                const double v = std::fabs(G[r][col]);
                if (v > maxAbs) { maxAbs = v; pivot = r; }
            }
            if (maxAbs < 1.0e-18)
                return;

            if (pivot != col)
            {
                for (int c = 0; c < 6; ++c)
                {
                    std::swap(G[col][c], G[pivot][c]);
                    std::swap(M[col][c], M[pivot][c]);
                }
            }

            const double invDiag = 1.0 / G[col][col];
            for (int c = 0; c < 6; ++c)
            {
                G[col][c] *= invDiag;
                M[col][c] *= invDiag;
            }

            for (int r = 0; r < 6; ++r)
            {
                if (r == col) continue;
                const double factor = G[r][col];
                for (int c = 0; c < 6; ++c)
                {
                    G[r][c] -= factor * G[col][c];
                    M[r][c] -= factor * M[col][c];
                }
            }
        }

        auto fillRow = [&](int row, int p, int q)
        {
            const double mp0 = M[p][0], mp1 = M[p][1], mp2 = M[p][2], mp4 = M[p][4], mp5 = M[p][5];
            const double mq0 = (q >= 0) ? M[q][0] : 0.0;
            const double mq1 = (q >= 0) ? M[q][1] : 0.0;
            const double mq2 = (q >= 0) ? M[q][2] : 0.0;
            const double mq4 = (q >= 0) ? M[q][4] : 0.0;
            const double mq5 = (q >= 0) ? M[q][5] : 0.0;

            K[row][0] = (mp0 - mq0) * Gs;
            K[row][1] = (mp0 - mp2) - (mq0 - mq2);
            K[row][2] = (mp1 - mp4) - (mq1 - mq4);
            K[row][3] = (mp1 - mp5) - (mq1 - mq5);
        };

        fillRow(0, 0, 2);
        fillRow(1, 1, 4);
        fillRow(2, 1, 5);
        fillRow(3, 3, -1);
    }

    double fs           = 192000.0;
    int    ctrlInterval = 32;
    int    ctrlCounter  = 0;
    double ctrlAlpha    = 0.02;
    bool   isSettled    = true;

    double cT = 0.55, cM = 0.50, cB = 0.55, cPab = 0.0, cR1 = 100000.0, cC1 = 330.0e-12, cC2 = 0.047e-6, cC3 = 0.022e-6;
    double tT = 0.55, tM = 0.50, tB = 0.55, tPab = 0.0, tR1 = 100000.0, tC1 = 330.0e-12, tC2 = 0.047e-6, tC3 = 0.022e-6;

    double Gc1 = 0.0, Gc2 = 0.0, Gc3 = 0.0;
    double sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
    double K[4][4] {};
};

// Authentic 11-Step Coupled Passive RC High & Low Filter Network (3-Node Closed-Form MNA)
// - True V1b (38k) -> Passive Low Shelf (R_lo || C_lo / R_lo_gnd) -> Passive High Contour
//   (R_hi || C_brt -> C_hi + R_floor || V2 Grid) ladder with real High x Low impedance coupling
// - Charge-preserving parameter smoothing for completely click-free 11-step switching
class MnaStepFilter
{
public:
    void prepare(double sampleRate) noexcept
    {
        fs = std::max(16000.0, sampleRate);
        ctrlInterval = std::max(8, static_cast<int>(std::round(fs / 6000.0)));
        ctrlAlpha = 1.0 - std::exp(-static_cast<double>(ctrlInterval) / std::max(1.0, 0.008 * fs));
        reset();
        update(3, 9, true);
    }

    void reset() noexcept
    {
        scLo = scBrt = scHi = 0.0;
        ctrlCounter = 0;
    }

    void sanitize() noexcept
    {
        scLo  = flushDenormal(scLo);
        scBrt = flushDenormal(scBrt);
        scHi  = flushDenormal(scHi);
    }

    void update(int highStep, int lowStep, bool snap = false) noexcept
    {
        // 11-Step Low Filter caps: Step 1 (tight bass cut) -> Step 9 (balanced ref) -> Step 11 (full open deep)
        static constexpr std::array<double, 11> kCLo {
            1.5e-9, 2.2e-9, 3.3e-9, 4.7e-9, 6.8e-9, 10.0e-9,
            14.0e-9, 20.0e-9, 30.0e-9, 62.0e-9, 220.0e-9
        };
        // 11-Step High Filter shunt caps, series damping floor resistors & bright bypass caps
        static constexpr std::array<double, 11> kCHi {
            10.0e-12, 33.0e-12, 82.0e-12, 160.0e-12, 270.0e-12, 410.0e-12,
            580.0e-12, 780.0e-12, 1.0e-9, 1.3e-9, 1.7e-9
        };
        static constexpr std::array<double, 11> kRFloor {
            0.0, 0.0, 4700.0, 10000.0, 15000.0, 18000.0,
            20000.0, 22000.0, 24000.0, 26000.0, 28000.0
        };
        static constexpr std::array<double, 11> kCBrt {
            560.0e-12, 220.0e-12, 47.0e-12, 1.0e-12, 1.0e-12, 1.0e-12,
            1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12
        };

        const size_t hi = static_cast<size_t>(std::clamp(highStep - 1, 0, 10));
        const size_t lo = static_cast<size_t>(std::clamp(lowStep  - 1, 0, 10));

        tCLo    = kCLo[lo];
        tCHi    = kCHi[hi];
        tRFloor = kRFloor[hi];
        tCBrt   = kCBrt[hi];

        if (snap)
        {
            cCLo = tCLo; cCHi = tCHi; cRFloor = tRFloor; cCBrt = tCBrt;
            recomputeMatrix(false);
            isSettled = true;
            ctrlCounter = 0;
        }
        else
        {
            isSettled = false;
        }
    }

    inline float process(float in) noexcept
    {
        if (!isSettled)
        {
            if (++ctrlCounter >= ctrlInterval)
            {
                ctrlCounter = 0;
                cCLo    += ctrlAlpha * (tCLo    - cCLo);
                cCHi    += ctrlAlpha * (tCHi    - cCHi);
                cRFloor += ctrlAlpha * (tRFloor - cRFloor);
                cCBrt   += ctrlAlpha * (tCBrt   - cCBrt);

                const double err = std::fabs(tCLo    - cCLo)    / 10.0e-9
                                 + std::fabs(tCHi    - cCHi)    / 500.0e-12
                                 + std::fabs(tRFloor - cRFloor) / 10000.0
                                 + std::fabs(tCBrt   - cCBrt)   / 100.0e-12;
                if (err < 1.0e-4)
                {
                    cCLo = tCLo; cCHi = tCHi; cRFloor = tRFloor; cCBrt = tCBrt;
                    isSettled = true;
                }
                recomputeMatrix(true);
            }
        }

        const double x     = std::isfinite(in) ? static_cast<double>(in) : 0.0;
        const double vcLo  = k00 * x + k01 * scLo + k02 * scBrt + k03 * scHi;
        const double vcBrt = k10 * x + k11 * scLo + k12 * scBrt + k13 * scHi;
        const double v2    = k20 * x + k21 * scLo + k22 * scBrt + k23 * scHi;

        const double vcHi  = alphaF * (v2 + cRFloor * scHi);

        scLo  = 2.0 * GcLo  * vcLo  - scLo;
        scBrt = 2.0 * GcBrt * vcBrt - scBrt;
        scHi  = 2.0 * GcHi  * vcHi  - scHi;

        // Unity-calibrated V2 passive insertion loss recovery (0.0 dB @ 1 kHz on default H=3, L=9)
        return static_cast<float>(v2 * 1.6334);
    }

private:
    void recomputeMatrix(bool preserveCapVoltage) noexcept
    {
        const double oldLo  = GcLo;
        const double oldBrt = GcBrt;
        const double oldHi  = GcHi;

        GcLo  = 2.0 * cCLo  * fs;
        GcBrt = 2.0 * cCBrt * fs;
        GcHi  = 2.0 * cCHi  * fs;

        if (preserveCapVoltage && oldLo > 0.0 && oldBrt > 0.0 && oldHi > 0.0)
        {
            scLo  *= (GcLo  / oldLo);
            scBrt *= (GcBrt / oldBrt);
            scHi  *= (GcHi  / oldHi);
        }

        constexpr double Gs    = 1.0 / 38000.0;
        constexpr double gRLo  = 1.0 / 240000.0;
        constexpr double gRLg  = 1.0 / 180000.0;
        constexpr double gRHi  = 1.0 / 82000.0;
        constexpr double gGrid = 1.0 / 330000.0;

        const double gLo  = gRLo + GcLo;
        const double gHi  = gRHi + GcBrt;
        alphaF            = 1.0 / (1.0 + GcHi * cRFloor);
        const double gOut = gGrid + GcHi * alphaF;

        const double a = Gs + gLo;
        const double b = gLo;
        const double c = gLo + gRLg + gHi;
        const double d = gHi;
        const double e = gHi + gOut;

        const double det = a * (c * e - d * d) - b * b * e;
        if (std::fabs(det) < 1.0e-30)
            return;
        const double invDet = 1.0 / det;

        const double m00 = (c * e - d * d) * invDet;
        const double m01 = (b * e)         * invDet;
        const double m02 = (b * d)         * invDet;
        const double m11 = (a * e)         * invDet;
        const double m12 = (a * d)         * invDet;
        const double m22 = (a * c - b * b) * invDet;

        k00 = (m00 - m01) * Gs;
        k01 = (m00 - 2.0 * m01 + m11);
        k02 = (m01 - m02 - m11 + m12);
        k03 = (m02 - m12) * alphaF;

        k10 = (m01 - m02) * Gs;
        k11 = k02;
        k12 = (m11 - 2.0 * m12 + m22);
        k13 = (m12 - m22) * alphaF;

        k20 = m02 * Gs;
        k21 = (m02 - m12);
        k22 = (m12 - m22);
        k23 = m22 * alphaF;
    }

    double fs           = 192000.0;
    int    ctrlInterval = 32;
    int    ctrlCounter  = 0;
    double ctrlAlpha    = 0.02;
    bool   isSettled    = true;

    double cCLo = 30.0e-9, cCHi = 82.0e-12, cRFloor = 4700.0, cCBrt = 47.0e-12;
    double tCLo = 30.0e-9, tCHi = 82.0e-12, tRFloor = 4700.0, tCBrt = 47.0e-12;

    double GcLo = 0.0, GcBrt = 0.0, GcHi = 0.0, alphaF = 1.0;
    double scLo = 0.0, scBrt = 0.0, scHi = 0.0;
    double k00 = 0.0, k01 = 0.0, k02 = 0.0, k03 = 0.0;
    double k10 = 0.0, k11 = 0.0, k12 = 0.0, k13 = 0.0;
    double k20 = 0.0, k21 = 0.0, k22 = 0.0, k23 = 0.0;
};

// Authentic 64-Stage Dispersive Long-Tank Tube Spring Reverb (1x Parallel Sidechain, ~2.5s RT60)
// - Parallel Send tapped post-V1b (pre-step-filters), Wet Return summed post-V2 (pre-PowerCore)
// - 12AT7 driver harmonic drip + lush 2.5s Accutronics-style long decay
// - Zero-CPU idle-skipped when Return == 0 (enabling pure single-pass 4x oversampling when dry!)
class TubeSpringReverb
{
public:
    void prepare(double sampleRate)
    {
        fs = std::max(8000.0, sampleRate);
        preHPF.prepare(fs);
        preHPF.setTarget(CytomicSVF::Mode::HighPass, 195.0, 0.707, 0.0, true);
        preLPF.prepare(fs, 4600.0, false);
        drvDcHPF.prepare(fs, 80.0, true);
        tankTiltLPF.prepare(fs, 3800.0, false);
        tankDripPeak.prepare(fs);
        tankDripPeak.setTarget(CytomicSVF::Mode::Bell, 2350.0, 2.2, 2.2, true);
        outDcHPF.prepare(fs, 120.0, true);

        drvBiasOff = std::tanh(kDrvBias);

        // Sample-rate invariant 64-stage dispersion & damping poles (referenced to 48 kHz)
        auto calcDispCoeff = [this](double coeffAt48k) noexcept -> float
        {
            const double k48 = (1.0 - coeffAt48k) / (1.0 + coeffAt48k);
            const double fc  = (48000.0 / kPi) * std::atan(k48);
            const double k   = std::tan(std::min(kPi * fc / fs, 1.45));
            return static_cast<float>(std::clamp((1.0 - k) / (1.0 + k), 0.05, 0.96));
        };
        dispCoeffA = calcDispCoeff(0.67);
        dispCoeffB = calcDispCoeff(0.72);

        const double srRatio = 48000.0 / fs;
        dampPoleA    = static_cast<float>(std::pow(0.22, srRatio));
        dampPoleB    = static_cast<float>(std::pow(0.25, srRatio));
        dampPoleBody = static_cast<float>(std::pow(0.28, srRatio));

        sendSmooth.prepare(fs, 0.012);
        returnSmooth.prepare(fs, 0.012);

        // Long-tank 3-spring acoustic delay lengths (~35..51 ms)
        const std::array<double, 4> delayMs { 35.1, 42.3, 29.7, 51.4 };
        for (size_t i = 0; i < 4; ++i)
        {
            const size_t len = std::max<size_t>(32, static_cast<size_t>(std::round(delayMs[i] * 0.001 * fs)));
            delayBuf[i].assign(len, 0.0f);
            delayIdx[i] = 0;
            dampLP[i] = 0.0f;
        }

        reset();
    }

    void reset() noexcept
    {
        preHPF.reset();
        preLPF.reset();
        drvDcHPF.reset();
        tankTiltLPF.reset();
        tankDripPeak.reset();
        outDcHPF.reset();
        driverSat.reset();
        for (auto& b : delayBuf) std::fill(b.begin(), b.end(), 0.0f);
        delayIdx.fill(0);
        dampLP.fill(0.0f);
        dispStateA.fill(0.0f);
        dispStateB.fill(0.0f);
        wasActive = false;
    }

    void sanitize() noexcept
    {
        preHPF.sanitize();
        preLPF.sanitize();
        drvDcHPF.sanitize();
        tankTiltLPF.sanitize();
        tankDripPeak.sanitize();
        outDcHPF.sanitize();
        for (auto& v : dampLP)     v = flushDenormalF(v);
        for (auto& v : dispStateA) v = flushDenormalF(v);
        for (auto& v : dispStateB) v = flushDenormalF(v);
    }

    void setControls(float sendNorm, float returnNorm, bool immediate = false) noexcept
    {
        if (immediate)
        {
            sendSmooth.setImmediate(sendNorm);
            returnSmooth.setImmediate(returnNorm);
        }
        else
        {
            sendSmooth.setTarget(sendNorm);
            returnSmooth.setTarget(returnNorm);
        }
    }

    bool isIdle() const noexcept
    {
        return !wasActive && returnSmooth.current < 1.0e-5f && returnSmooth.target < 1.0e-5f;
    }

    // Returns ONLY the wet reverb return signal (for true parallel summing with the oversampled dry path)
    inline float processWetOnly(float sendIn) noexcept
    {
        const float send = sendSmooth.next();
        const float ret  = returnSmooth.next();

        if (ret < 1.0e-5f || delayBuf[0].empty())
        {
            if (wasActive)
                reset();
            return 0.0f;
        }
        wasActive = true;

        if (!std::isfinite(sendIn))
            sendIn = 0.0f;

        const float filtered = preLPF.process(preHPF.process(sendIn));

        // Pure 1x ADAA-1 DC-biased 12AT7 driver (zero wavefolding, zero 1x aliasing, clean zero at send=0)
        const double drvIn    = static_cast<double>(filtered) * (static_cast<double>(send) * 2.40);
        const double driveRaw = (static_cast<double>(driverSat.process(drvIn + kDrvBias)) - drvBiasOff) * 0.78;

        // 80 Hz reverb transformer AC coupling (blocks DC amplification in feedback tank)
        const float drive = drvDcHPF.process(static_cast<float>(driveRaw));

        // Spring A (32-stage dispersive allpass chain, long ~2.5s decay)
        float springA = drive + dampLP[0] * 0.878f;
        const float coeffA = dispCoeffA;
        for (size_t s = 0; s < kDispStages; ++s)
        {
            const float z = dispStateA[s];
            const float w = springA + coeffA * z;
            springA = z - coeffA * w;
            dispStateA[s] = w;
        }
        const float outA = delayBuf[0][delayIdx[0]];
        delayBuf[0][delayIdx[0]] = springA;
        if (++delayIdx[0] >= delayBuf[0].size()) delayIdx[0] = 0;
        dampLP[0] = outA * (1.0f - dampPoleA) + dampLP[0] * dampPoleA;

        // Spring B (32-stage dispersive allpass chain, slightly darker & longer tail)
        float springB = drive * 0.94f + dampLP[1] * 0.892f;
        const float coeffB = dispCoeffB;
        for (size_t s = 0; s < kDispStages; ++s)
        {
            const float z = dispStateB[s];
            const float w = springB + coeffB * z;
            springB = z - coeffB * w;
            dispStateB[s] = w;
        }
        const float outB = delayBuf[1][delayIdx[1]];
        delayBuf[1][delayIdx[1]] = springB;
        if (++delayIdx[1] >= delayBuf[1].size()) delayIdx[1] = 0;
        dampLP[1] = outB * (1.0f - dampPoleB) + dampLP[1] * dampPoleB;

        // Secondary tank body & cross-coupled spring shimmer
        float bodySum = 0.0f;
        const float bodyAlpha = 1.0f - dampPoleBody;
        for (size_t i = 2; i < 4; ++i)
        {
            auto& buf = delayBuf[i];
            size_t& idx = delayIdx[i];
            const float delayed = buf[idx];
            dampLP[i] = delayed * bodyAlpha + dampLP[i] * dampPoleBody;
            buf[idx] = (outA + outB) * 0.22f + dampLP[i] * 0.82f;
            if (++idx >= buf.size()) idx = 0;
            bodySum += delayed;
        }

        const float tankRaw   = outA * 0.44f + outB * 0.40f + bodySum * 0.16f;
        const float tankOut   = tankTiltLPF.process(tankDripPeak.process(tankRaw));
        // 120 Hz recovery coupling cap HPF (final DC & sub-mud guard)
        const float tankClean = outDcHPF.process(tankOut);
        return tankClean * (ret * 0.72f);
    }

    inline float process(float dry) noexcept
    {
        return dry + processWetOnly(dry);
    }

private:
    static constexpr size_t kDispStages = 32; // 32 + 32 = 64-stage dispersive physical spring tank
    static constexpr double kDrvBias    = 0.16;

    double fs         = 48000.0;
    double drvBiasOff = 0.1586485;
    CytomicSVF preHPF, tankDripPeak;
    TptOnePole preLPF, drvDcHPF, tankTiltLPF, outDcHPF;
    AdaaTanh   driverSat;
    OnePoleSmooth sendSmooth, returnSmooth;
    std::array<std::vector<float>, 4> delayBuf;
    std::array<size_t, 4> delayIdx { 0, 0, 0, 0 };
    std::array<float, 4>  dampLP { 0.0f, 0.0f, 0.0f, 0.0f };
    std::array<float, kDispStages> dispStateA {};
    std::array<float, kDispStages> dispStateB {};
    float dispCoeffA = 0.67f, dispCoeffB = 0.72f;
    float dampPoleA = 0.22f, dampPoleB = 0.25f, dampPoleBody = 0.28f;
    bool wasActive = false;
};

// Phase-Coherent Closed-Back 4x12 EVM12L Dynamic Cabinet (MK VI — Restored 1.5..2.8 kHz Piano Punch)
class Closed4x12DynamicCab
{
public:
    void prepare(double fs) noexcept
    {
        fs = std::max(8000.0, fs);

        // 1. Common Closed-Back 4x12 EVM12L Foundation
        subRumbleHPF.prepare(fs); subRumbleHPF.setTarget(CytomicSVF::Mode::HighPass, 50.0, 0.72, 0.0, true);
        cabResonance.prepare(fs); cabResonance.setTarget(CytomicSVF::Mode::Bell, 96.0, 1.35, 1.8, true);
        woodBody.prepare(fs);     woodBody.setTarget(CytomicSVF::Mode::Bell, 210.0, 1.05, 0.8, true);
        lowMidClean.prepare(fs);  lowMidClean.setTarget(CytomicSVF::Mode::Bell, 360.0, 1.20, -1.1, true);

        // 2. Mic A: Dynamic Cap-Edge (Open Upper-Mid Articulation + 24 dB/oct LPF)
        sm57Mid.prepare(fs);       sm57Mid.setTarget(CytomicSVF::Mode::Bell, 1100.0, 0.85, 1.8, true);
        sm57BaffleDip.prepare(fs); sm57BaffleDip.setTarget(CytomicSVF::Mode::Bell, 1550.0, 3.40, -0.5, true);
        sm57Pres.prepare(fs);      sm57Pres.setTarget(CytomicSVF::Mode::Bell, 2500.0, 1.00, 3.1, true);
        sm57Air.prepare(fs);       sm57Air.setTarget(CytomicSVF::Mode::Bell, 4250.0, 1.65, 1.4, true);
        sm57Fizz.prepare(fs);      sm57Fizz.setTarget(CytomicSVF::Mode::Bell, 6200.0, 3.20, -3.2, true);
        sm57Lpf1.prepare(fs);      sm57Lpf1.setTarget(CytomicSVF::Mode::LowPass, 5700.0, 0.72, 0.0, true);
        sm57Lpf2.prepare(fs);      sm57Lpf2.setTarget(CytomicSVF::Mode::LowPass, 6800.0, 0.707, 0.0, true);

        // 3. Mic B: Phase-Aligned Ribbon (Warm Weight & Silky Upper Mids)
        r121Prox.prepare(fs); r121Prox.setTarget(CytomicSVF::Mode::LowShelf, 145.0, 0.70, 1.9, true);
        r121Warm.prepare(fs); r121Warm.setTarget(CytomicSVF::Mode::Bell, 540.0, 0.85, 1.1, true);
        r121Lpf1.prepare(fs); r121Lpf1.setTarget(CytomicSVF::Mode::LowPass, 4300.0, 0.68, 0.0, true);
        r121Lpf2.prepare(fs); r121Lpf2.setTarget(CytomicSVF::Mode::LowPass, 5600.0, 0.707, 0.0, true);

        bleedLPF.prepare(fs, 2600.0, false);
        floorLPF.prepare(fs, 1300.0, false);
        coneLfLPF.prepare(fs, 165.0, false);

        // Midrange Paper Cone Breakup ("Cone Cry", 1.8..3.2 kHz) + Dynamic Voice-Coil Inductance (Le)
        coneBreakupLPF.prepare(fs, 3200.0, false);
        coneBreakupHPF.prepare(fs, 1750.0, true);
        const double kLeHi = std::tan(std::min(kPi * std::min(13500.0, fs * 0.43) / fs, 1.45));
        const double kLeLo = std::tan(std::min(kPi * std::min(9200.0,  fs * 0.40) / fs, 1.45));
        leGOpen   = kLeHi / (1.0 + kLeHi);
        leGClosed = kLeLo / (1.0 + kLeLo);
        excAtk = static_cast<float>(std::exp(-1.0 / (0.010 * fs)));
        excRel = static_cast<float>(std::exp(-1.0 / (0.080 * fs)));

        // Precompute pure ADAA-1 DC-bias offsets & unity small-signal normalization
        coneBiasOff = std::tanh(kConeBias);
        coneNorm    = 1.0 / (kConeDrive * (1.0 - coneBiasOff * coneBiasOff));
        ironBiasOff = std::tanh(kIronBias);
        ironNorm    = 1.0 / (1.0 - ironBiasOff * ironBiasOff);

        // Studio Console Transformer Mic Preamp (Iron Low-End Saturation, NO post-LPF 10 kHz fizz boost)
        consoleIronLPF.prepare(fs, 145.0, false);
        consoleWeight.prepare(fs); consoleWeight.setTarget(CytomicSVF::Mode::Bell, 110.0, 0.85, 0.55, true);
        consoleDcHPF.prepare(fs, 8.0, true);

        thermAtk = static_cast<float>(std::exp(-1.0 / (0.350 * fs)));
        thermRel = static_cast<float>(std::exp(-1.0 / (1.150 * fs)));

        r121PhaseSamples = std::clamp(static_cast<float>(0.00003 * fs), 0.5f, static_cast<float>(kPhaseBufSize - 2));

        tapBaffle  = std::clamp(static_cast<float>(0.00048 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tapAdj1    = std::clamp(static_cast<float>(0.00095 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tapAdj2    = std::clamp(static_cast<float>(0.00152 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tapAdjDiag = std::clamp(static_cast<float>(0.00220 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tapFloor1  = std::clamp(static_cast<float>(0.00460 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tapFloor2  = std::clamp(static_cast<float>(0.00720 * fs), 1.0f, static_cast<float>(kBufSize - 2));

        reset();
    }

    void reset() noexcept
    {
        subRumbleHPF.reset(); cabResonance.reset(); woodBody.reset(); lowMidClean.reset();
        sm57Mid.reset(); sm57BaffleDip.reset(); sm57Pres.reset(); sm57Air.reset();
        sm57Fizz.reset(); sm57Lpf1.reset(); sm57Lpf2.reset();
        r121Prox.reset(); r121Warm.reset(); r121Lpf1.reset(); r121Lpf2.reset();
        bleedLPF.reset(); floorLPF.reset(); coneLfLPF.reset();
        coneBreakupLPF.reset(); coneBreakupHPF.reset();
        consoleIronLPF.reset(); consoleWeight.reset(); consoleDcHPF.reset();
        adaaConeMid.reset(); adaaConsoleIron.reset();

        erBuf.fill(0.0f);
        r121DelayBuf.fill(0.0f);
        erWriteIdx    = 0;
        phaseWriteIdx = 0;
        thermalEnv    = 0.0f;
        excursionEnv  = 0.0f;
        leState       = 0.0;
    }

    void sanitize() noexcept
    {
        subRumbleHPF.sanitize(); cabResonance.sanitize(); woodBody.sanitize(); lowMidClean.sanitize();
        sm57Mid.sanitize(); sm57BaffleDip.sanitize(); sm57Pres.sanitize(); sm57Air.sanitize();
        sm57Fizz.sanitize(); sm57Lpf1.sanitize(); sm57Lpf2.sanitize();
        r121Prox.sanitize(); r121Warm.sanitize(); r121Lpf1.sanitize(); r121Lpf2.sanitize();
        bleedLPF.sanitize(); floorLPF.sanitize(); coneLfLPF.sanitize();
        coneBreakupLPF.sanitize(); coneBreakupHPF.sanitize();
        consoleIronLPF.sanitize(); consoleWeight.sanitize(); consoleDcHPF.sanitize();
        thermalEnv   = flushDenormalF(thermalEnv);
        excursionEnv = flushDenormalF(excursionEnv);
        leState      = flushDenormal(leState);
    }

    inline float process(float x) noexcept
    {
        if (!std::isfinite(x))
            return 0.0f;

        const float energy = std::min(4.0f, x * x);
        const float tCoeff = (energy > thermalEnv) ? thermAtk : thermRel;
        thermalEnv = tCoeff * thermalEnv + (1.0f - tCoeff) * energy;
        const float coneIn = x / (1.0f + std::min(0.14f, thermalEnv * 0.12f));

        // Excursion envelope for dynamic Voice-Coil Inductance (Le) modulation
        const float absCone = std::fabs(coneIn);
        const float excC    = (absCone > excursionEnv) ? excAtk : excRel;
        excursionEnv = excC * excursionEnv + (1.0f - excC) * absCone;

        // Monotonic Sub-165 Hz Duffing suspension nonlinearity (zero wavefolding)
        const float lf    = coneLfLPF.process(coneIn);
        const float hf    = coneIn - lf;
        const float lf2   = lf * lf;
        const float lfSat = lf - 0.075f * lf * lf2 / (1.0f + 0.6f * lf2);
        const float mechOut = lfSat + hf;

        // 1.8..3.2 kHz Midrange Paper Cone Breakup: Pure 1x ADAA-1 DC-biased saturation (no aliasing / no wavefolding)
        const float midBand = coneBreakupHPF.process(coneBreakupLPF.process(mechOut));
        const double midDrv = static_cast<double>(midBand) * kConeDrive;
        const double midSat = (static_cast<double>(adaaConeMid.process(midDrv + kConeBias)) - coneBiasOff) * coneNorm;
        const float midHarm = static_cast<float>(midSat) - midBand;
        float spk = mechOut + midHarm * 0.18f;

        // Dynamic Voice-Coil Inductance (Le) HF rounding under heavy speaker excursion
        const double leMod = std::clamp(static_cast<double>(excursionEnv) * 0.22, 0.0, 1.0);
        const double leG   = leGOpen + leMod * (leGClosed - leGOpen);
        const double vLe   = (static_cast<double>(spk) - leState) * leG;
        const double leOut = vLe + leState;
        leState = leOut + vLe;
        spk = static_cast<float>(leOut);

        spk = subRumbleHPF.process(spk);
        spk = cabResonance.process(spk);
        spk = woodBody.process(spk);
        spk = lowMidClean.process(spk);

        float m57 = sm57Mid.process(spk);
        m57 = sm57BaffleDip.process(m57);
        m57 = sm57Pres.process(m57);
        m57 = sm57Air.process(m57);
        m57 = sm57Fizz.process(m57);
        m57 = sm57Lpf1.process(m57);
        m57 = sm57Lpf2.process(m57);

        float m121 = r121Prox.process(spk);
        m121 = r121Warm.process(m121);
        m121 = r121Lpf1.process(m121);
        m121 = r121Lpf2.process(m121);

        r121DelayBuf[phaseWriteIdx] = m121;
        const float m121Aligned = readPhaseTap(r121PhaseSamples);
        phaseWriteIdx = (phaseWriteIdx + 1) & kPhaseBufMask;

        const float direct = (m57 * 0.67f) + (m121Aligned * 0.36f);

        erBuf[erWriteIdx] = direct;
        const float tBaf  = readErTap(tapBaffle);
        const float tAdj1 = readErTap(tapAdj1);
        const float tAdj2 = readErTap(tapAdj2);
        const float tDiag = readErTap(tapAdjDiag);
        const float tFlr1 = readErTap(tapFloor1);
        const float tFlr2 = readErTap(tapFloor2);
        erWriteIdx = (erWriteIdx + 1) & kBufMask;

        const float adjBleed    = bleedLPF.process(tAdj1 * 0.075f - tAdj2 * 0.045f + tDiag * 0.040f);
        const float floorBounce = floorLPF.process(tFlr1 * 0.055f - tFlr2 * 0.038f);

        float micMix = (direct - (tBaf * 0.032f) + adjBleed + floorBounce) * 0.92f;

        // Pure 1x ADAA-1 DC-biased Console Transformer Mic Preamp (Iron Low-End Saturation)
        const float ironLow  = consoleIronLPF.process(micMix);
        const float ironHigh = micMix - ironLow;
        constexpr double kIronHead = 2.4;
        const double iu = static_cast<double>(ironLow) / kIronHead;
        const float ironSat = static_cast<float>(
            (kIronHead * ironNorm) * (static_cast<double>(adaaConsoleIron.process(iu + kIronBias)) - ironBiasOff));
        float consoleOut = ironSat + ironHigh;
        consoleOut = consoleWeight.process(consoleOut);
        return consoleDcHPF.process(consoleOut);
    }

private:
    static constexpr size_t kBufSize      = 2048;
    static constexpr size_t kBufMask      = kBufSize - 1;
    static constexpr size_t kPhaseBufSize = 64;
    static constexpr size_t kPhaseBufMask = kPhaseBufSize - 1;
    static constexpr double kConeDrive    = 0.85;
    static constexpr double kConeBias     = 0.18;
    static constexpr double kIronBias     = 0.09;

    inline float readErTap(float delaySamples) const noexcept
    {
        const size_t dInt = static_cast<size_t>(delaySamples);
        const float frac  = delaySamples - static_cast<float>(dInt);
        const size_t idx0 = (erWriteIdx - dInt) & kBufMask;
        const size_t idx1 = (idx0 - 1) & kBufMask;
        return erBuf[idx0] + frac * (erBuf[idx1] - erBuf[idx0]);
    }

    inline float readPhaseTap(float delaySamples) const noexcept
    {
        const size_t dInt = static_cast<size_t>(delaySamples);
        const float frac  = delaySamples - static_cast<float>(dInt);
        const size_t idx0 = (phaseWriteIdx - dInt) & kPhaseBufMask;
        const size_t idx1 = (idx0 - 1) & kPhaseBufMask;
        return r121DelayBuf[idx0] + frac * (r121DelayBuf[idx1] - r121DelayBuf[idx0]);
    }

    CytomicSVF subRumbleHPF, cabResonance, woodBody, lowMidClean;
    CytomicSVF sm57Mid, sm57BaffleDip, sm57Pres, sm57Air, sm57Fizz, sm57Lpf1, sm57Lpf2;
    CytomicSVF r121Prox, r121Warm, r121Lpf1, r121Lpf2;
    TptOnePole bleedLPF, floorLPF, coneLfLPF;
    TptOnePole coneBreakupLPF, coneBreakupHPF, consoleIronLPF, consoleDcHPF;
    CytomicSVF consoleWeight;
    AdaaTanh   adaaConeMid, adaaConsoleIron;

    double coneBiasOff = 0.1780809, coneNorm = 1.215007;
    double ironBiasOff = 0.0897578, ironNorm = 1.008122;

    std::array<float, kBufSize>      erBuf {};
    std::array<float, kPhaseBufSize> r121DelayBuf {};
    size_t erWriteIdx    = 0;
    size_t phaseWriteIdx = 0;

    float r121PhaseSamples = 2.0f;
    float tapBaffle = 23.0f, tapAdj1 = 46.0f, tapAdj2 = 73.0f, tapAdjDiag = 105.0f, tapFloor1 = 220.0f, tapFloor2 = 345.0f;
    float thermAtk = 0.999f, thermRel = 0.9998f, thermalEnv = 0.0f;
    float excAtk = 0.995f, excRel = 0.999f, excursionEnv = 0.0f;
    double leGOpen = 0.45, leGClosed = 0.30, leState = 0.0;
};

struct AmpParams
{
    bool  fetOn      = false;
    float fetGain    = 4.5f;
    float volume     = 5.5f;
    bool  shine      = false;
    bool  apollo     = false;
    int   mode       = 0;     // 0=Full(Rock), 1=Half(PAB Ground-Lift), 2=Crescent(Jazz)
    float treble     = 5.5f;
    float middle     = 5.0f;
    float bass       = 5.5f;
    int   highFilter = 3;
    int   lowFilter  = 9;
    float master     = 6.0f;
    float presence   = 4.0f;
    int   powerMode  = 1;     // 0 = 150W 6550A UL, 1 = 150W 6550A Pentode (#007), 2 = 100W 6L6GC (#002)
};

// High-B+ 12AX7 Triode Stage (3-Iter NR ZDF + ADAA-1 + Dynamic Miller LPF + Dynamic Cathode Bias Shift)
struct TriodeStage
{
    struct AdaaAsymTriode
    {
        static constexpr double kPosKnee  = 0.14;
        static constexpr double kPosLimit = 0.92;
        static constexpr double kPosSpan  = kPosLimit - kPosKnee;
        static constexpr double kInvPos   = 1.0 / kPosSpan;

        static constexpr double kNegKnee  = 0.02;
        static constexpr double kNegLimit = 1.18;
        static constexpr double kNegSpan  = kNegLimit - kNegKnee;
        static constexpr double kInvNeg   = 1.0 / kNegSpan;

        double xPrev  = 0.0;
        double f1Prev = 0.0;
        bool   primed = false;

        void reset() noexcept
        {
            xPrev  = 0.0;
            f1Prev = 0.0;
            primed = false;
        }

        static inline double eval(double x) noexcept
        {
            if (!std::isfinite(x))
                return 0.0;
            if (x >= 0.0)
            {
                if (x <= kPosKnee)
                    return x;
                const double u = (x - kPosKnee) * kInvPos;
                return kPosKnee + kPosSpan * std::tanh(u);
            }
            const double ax = -x;
            if (ax <= kNegKnee)
                return x;
            const double u = (ax - kNegKnee) * kInvNeg;
            return -(kNegKnee + kNegSpan * std::tanh(u));
        }

        static inline double antideriv(double x) noexcept
        {
            if (!std::isfinite(x))
                return 0.0;
            if (x >= 0.0)
            {
                if (x <= kPosKnee)
                    return 0.5 * x * x;
                const double u  = (x - kPosKnee) * kInvPos;
                const double lc = u + std::log1p(std::exp(-2.0 * u)) - kLn2;
                return 0.5 * kPosKnee * kPosKnee + kPosKnee * (x - kPosKnee) + kPosSpan * kPosSpan * lc;
            }
            const double ax = -x;
            if (ax <= kNegKnee)
                return 0.5 * ax * ax;
            const double u  = (ax - kNegKnee) * kInvNeg;
            const double lc = u + std::log1p(std::exp(-2.0 * u)) - kLn2;
            return 0.5 * kNegKnee * kNegKnee + kNegKnee * (ax - kNegKnee) + kNegSpan * kNegSpan * lc;
        }

        static inline double slopeAt(double x) noexcept
        {
            if (!std::isfinite(x))
                return 1.0;
            if (x >= 0.0)
            {
                if (x <= kPosKnee)
                    return 1.0;
                const double th = std::tanh((x - kPosKnee) * kInvPos);
                return std::max(0.25, 1.0 - th * th);
            }
            const double ax = -x;
            if (ax <= kNegKnee)
                return 1.0;
            const double th = std::tanh((ax - kNegKnee) * kInvNeg);
            return std::max(0.25, 1.0 - th * th);
        }

        inline double process(double x) noexcept
        {
            if (!std::isfinite(x))
                x = 0.0;
            const double f1 = antideriv(x);
            if (!primed)
            {
                primed = true;
                xPrev  = x;
                f1Prev = f1;
                return eval(x);
            }

            const double dx = x - xPrev;
            const double y  = (std::fabs(dx) > 1.0e-4)
                                ? (f1 - f1Prev) / dx
                                : eval(0.5 * (x + xPrev));

            xPrev  = x;
            f1Prev = f1;
            return y;
        }
    };

    float      gridCapV    = 0.0f;
    float      cathBiasV   = 0.0f;
    float      millerEnv   = 0.0f;
    float      atk         = 0.99f;
    float      rel         = 0.9995f;
    float      cathAtk     = 0.999f;
    float      cathRel     = 0.9998f;
    float      milAtk      = 0.98f;
    float      milRel      = 0.996f;
    double     millerGLo   = 0.18;
    double     millerGHi   = 0.28;
    double     millerState = 0.0;
    TptOnePole couplingHPF;
    AdaaAsymTriode adaaPlate;

    void prepare(double fs, double millerHz, double hpHz) noexcept
    {
        fs = std::max(8000.0, fs);
        atk     = static_cast<float>(std::exp(-1.0 / (0.0018 * fs)));
        rel     = static_cast<float>(std::exp(-1.0 / (0.055  * fs)));
        cathAtk = static_cast<float>(std::exp(-1.0 / (0.012  * fs)));
        cathRel = static_cast<float>(std::exp(-1.0 / (0.048  * fs)));
        milAtk  = static_cast<float>(std::exp(-1.0 / (0.0004 * fs)));
        milRel  = static_cast<float>(std::exp(-1.0 / (0.0035 * fs)));

        const double fLo = std::clamp(millerHz, 1000.0, fs * 0.40);
        const double fHi = std::clamp(millerHz * 1.65, fLo, fs * 0.43);
        const double kLo = std::tan(std::min(kPi * fLo / fs, 1.45));
        const double kHi = std::tan(std::min(kPi * fHi / fs, 1.45));
        millerGLo = kLo / (1.0 + kLo);
        millerGHi = kHi / (1.0 + kHi);

        couplingHPF.prepare(fs, hpHz, true);
        reset();
    }

    void reset() noexcept
    {
        gridCapV    = 0.0f;
        cathBiasV   = 0.0f;
        millerEnv   = 0.0f;
        millerState = 0.0;
        couplingHPF.reset();
        adaaPlate.reset();
    }

    void sanitize() noexcept
    {
        gridCapV    = flushDenormalF(gridCapV);
        cathBiasV   = flushDenormalF(cathBiasV);
        millerEnv   = flushDenormalF(millerEnv);
        millerState = flushDenormal(millerState);
        couplingHPF.sanitize();
    }

    static inline double safeSoftplus(double u) noexcept
    {
        if (u > 20.0)  return u;
        if (u < -20.0) return 0.0;
        return std::log1p(std::exp(u));
    }

    static inline double safeSigmoid(double u) noexcept
    {
        const double c = std::clamp(u, -20.0, 20.0);
        return 1.0 / (1.0 + std::exp(-c));
    }

    inline float process(float in, float drive, float headroom, float asym,
                         float gridThresh, float outScale, float railScale,
                         bool enableBlocking = true) noexcept
    {
        const double pre     = std::isfinite(in) ? static_cast<double>(in * drive) : 0.0;
        const double rScale  = std::max(0.5, static_cast<double>(railScale));
        const double hRoom   = std::max(0.25, static_cast<double>(headroom)) * rScale;
        const double vThresh = static_cast<double>(gridThresh) * rScale;

        // 1. ZDF Grid Conduction + Coupling-Cap Grid Blocking + Dynamic Cathode Bias Shift (Rk//Ck)
        const double vIn  = pre - (enableBlocking ? static_cast<double>(gridCapV) : 0.0)
                                - static_cast<double>(cathBiasV) * (hRoom * 0.22);
        const double rgGg = enableBlocking ? 0.42 : 0.22;
        constexpr double kG = 6.8;

        double vg = vIn;
        for (int iter = 0; iter < 3; ++iter)
        {
            const double u  = kG * (vg - vThresh);
            const double ig = rgGg * safeSoftplus(u);
            const double f  = vg + ig - vIn;
            const double df = 1.0 + rgGg * kG * safeSigmoid(u);
            vg -= f / df;
        }

        if (enableBlocking)
        {
            const double gridCurrent = std::max(0.0, vIn - vg);
            const float  capTarget   = static_cast<float>(gridCurrent * 0.22);
            const float  coeff       = (capTarget > gridCapV) ? atk : rel;
            gridCapV = coeff * gridCapV + (1.0f - coeff) * capTarget;
        }
        else
        {
            gridCapV = 0.0f;
        }

        // 2. Monotonic Asymmetric 12AX7 Plate Transfer (Pure C2 ADAA-1, Zero Wavefolding)
        const double vNorm      = vg / hRoom;
        const double dynBias    = -std::clamp(static_cast<double>(asym) * 1.45 + static_cast<double>(cathBiasV) * 0.14, 0.0, 0.30);
        const double biasOff    = AdaaAsymTriode::eval(dynBias);
        const double invSlope   = 1.0 / AdaaAsymTriode::slopeAt(dynBias);
        const double plate      = (hRoom * invSlope) * (adaaPlate.process(vNorm + dynBias) - biasOff);

        // Update Dynamic Cathode Bias Shift (Rk//Ck touch bloom)
        const float cathTarget = std::clamp(static_cast<float>(std::max(0.0, vNorm - 0.38) * 0.22), 0.0f, 0.16f);
        const float cathC      = (cathTarget > cathBiasV) ? cathAtk : cathRel;
        cathBiasV = cathC * cathBiasV + (1.0f - cathC) * cathTarget;

        // Update Dynamic Miller Opening Envelope
        const double v2    = vNorm * vNorm;
        const float satAmt = static_cast<float>(std::clamp((v2 * 0.85) / (1.0 + 0.12 * v2), 0.0, 1.0));
        const float milC   = (satAmt > millerEnv) ? milAtk : milRel;
        millerEnv = milC * millerEnv + (1.0f - milC) * satAmt;

        // 3. Post-Clip Dynamic Miller Capacitance LPF (tames upper harmonics generated by grid/plate clipping)
        const double dynMilG = std::clamp(millerGLo + static_cast<double>(millerEnv) * (millerGHi - millerGLo), millerGLo, millerGHi);
        const double vMil    = (plate - millerState) * dynMilG;
        const double milOut  = vMil + millerState;
        millerState          = milOut + vMil;

        return couplingHPF.process(static_cast<float>(milOut) * outScale);
    }
};

// Authentic 150W Series-150 Preamp Core (MK VI):
// Split into two cleanly tappable stages for authentic parallel Reverb Send/Return:
//   [Part A] JFET -> Direct-Grid V1a -> Exact MNA Tone Stack (Rock/PAB-Lift/Jazz-Shift/Apollo)
//            -> Volume + Variable-Cutoff Shine -> V1b + 220k LNFB -> 1M//33pF Shimmer  [REVERB SEND TAP]
//   [Part B] 11-Step Resonant High & Low Filters -> Dedicated V2 Filter Recovery Triode  [+ REVERB RETURN SUM]
class PreampCore
{
public:
    void prepare(double osRate) noexcept
    {
        fs = std::max(16000.0, osRate);

        inputGridLPF.prepare(fs, 22000.0, false);
        analogNoiseLPF.prepare(fs, 2600.0, false);
        humStep = static_cast<float>(2.0 * kPi * 60.0 / fs);
        humCos  = 1.0f; humSin = 0.0f;
        humDCos = std::cos(humStep); humDSin = std::sin(humStep);
        fetHPF.prepare(fs, 75.0, true);
        fetDrainHPF.prepare(fs, 22.0, true);

        v1aStage.prepare(fs, 24000.0, 20.0);
        v1bStage.prepare(fs, 22000.0, 24.0);
        v2RecoveryStage.prepare(fs, 25000.0, 18.0);
        toneStack.prepare(fs);

        shineShelf.prepare(fs);
        apolloWarmth.prepare(fs);
        lnfbBandLPF.prepare(fs, 9200.0, false);
        lnfbSmoothLPF.prepare(fs);
        lnfbSmoothLPF.setTarget(CytomicSVF::Mode::HighShelf, 8200.0, 0.707, -1.0, true);

        shimmerFilter.prepare(fs);
        shimmerFilter.setTarget(CytomicSVF::Mode::HighShelf, 4600.0, 0.707, 1.35, true);
        voice6L6Body.prepare(fs);
        voice6L6Body.setTarget(CytomicSVF::Mode::Bell, 420.0, 0.75, 0.0, true);
        stepFilter.prepare(fs);

        lnfbAtk = static_cast<float>(std::exp(-1.0 / (0.003 * fs)));
        lnfbRel = static_cast<float>(std::exp(-1.0 / (0.065 * fs)));

        fetMixSmooth.prepare(fs, 0.010);
        fetDriveSmooth.prepare(fs, 0.012);
        volGainSmooth.prepare(fs, 0.012);
        shineMixSmooth.prepare(fs, 0.012);
        apolloMixSmooth.prepare(fs, 0.010);
        mode6L6Smooth.prepare(fs, 0.015);

        reset();
        forceUpdate = true;
    }

    void reset() noexcept
    {
        inputGridLPF.reset(); analogNoiseLPF.reset(); fetHPF.reset(); fetDrainHPF.reset();
        humCos = 1.0f; humSin = 0.0f;
        v1aStage.reset(); v1bStage.reset(); v2RecoveryStage.reset();
        toneStack.reset();
        shineShelf.reset(); apolloWarmth.reset();
        lnfbBandLPF.reset(); lnfbSmoothLPF.reset();
        shimmerFilter.reset(); voice6L6Body.reset(); stepFilter.reset();
        adaaFet.reset();
        lnfbEnv = 0.0f;
        v1bFbState = 0.0f;
        fetWasActive    = false;
        apolloWasActive = false;
        shineWasActive  = false;
    }

    void sanitize() noexcept
    {
        inputGridLPF.sanitize(); analogNoiseLPF.sanitize(); fetHPF.sanitize(); fetDrainHPF.sanitize();
        v1aStage.sanitize(); v1bStage.sanitize(); v2RecoveryStage.sanitize();
        toneStack.sanitize();
        shineShelf.sanitize(); apolloWarmth.sanitize();
        lnfbBandLPF.sanitize(); lnfbSmoothLPF.sanitize();
        shimmerFilter.sanitize(); voice6L6Body.sanitize(); stepFilter.sanitize();
        lnfbEnv = flushDenormalF(lnfbEnv);
        v1bFbState = flushDenormalF(v1bFbState);
    }

    void updateParameters(const AmpParams& p) noexcept
    {
        const float v = std::clamp(p.volume * 0.1f, 0.0f, 1.0f);

        const float targetFetMix    = p.fetOn ? 1.0f : 0.0f;
        const float targetFetDrive  = 1.0f + p.fetGain * 0.34f;
        const float targetVolGain   = 3.70f * std::pow(v, 2.35f);
        const float targetShineMix  = p.shine ? 1.0f : 0.0f;
        const float targetApolloMix = p.apollo ? 1.0f : 0.0f;
        const float targetMode6L6   = (p.powerMode == 2) ? 1.0f : 0.0f;

        if (forceUpdate)
        {
            fetMixSmooth.setImmediate(targetFetMix);
            fetDriveSmooth.setImmediate(targetFetDrive);
            volGainSmooth.setImmediate(targetVolGain);
            shineMixSmooth.setImmediate(targetShineMix);
            apolloMixSmooth.setImmediate(targetApolloMix);
            mode6L6Smooth.setImmediate(targetMode6L6);
        }
        else
        {
            fetMixSmooth.setTarget(targetFetMix);
            fetDriveSmooth.setTarget(targetFetDrive);
            volGainSmooth.setTarget(targetVolGain);
            shineMixSmooth.setTarget(targetShineMix);
            apolloMixSmooth.setTarget(targetApolloMix);
            mode6L6Smooth.setTarget(targetMode6L6);
        }

        if (forceUpdate || (p.powerMode == 2) != (last.powerMode == 2))
        {
            // Authentic #002 / 100W 6L6GC chewy vocal midrange bloom vs 150W 6550A wide hi-fi foundation
            voice6L6Body.setTarget(CytomicSVF::Mode::Bell, 480.0, 0.68, (p.powerMode == 2) ? 2.4 : 0.0, forceUpdate);
        }

        const bool eqChanged = forceUpdate ||
            p.treble != last.treble || p.middle != last.middle || p.bass != last.bass ||
            p.shine != last.shine || p.apollo != last.apollo || p.mode != last.mode ||
            p.volume != last.volume;

        if (eqChanged)
        {
            toneStack.update(static_cast<double>(p.treble) * 0.1,
                             static_cast<double>(p.middle) * 0.1,
                             static_cast<double>(p.bass)   * 0.1,
                             p.apollo, p.mode == 1, p.mode == 2, forceUpdate);

            // Authentic physical Bright Cap across 1M log Volume pot:
            // Low volume -> lower cutoff (~1.5..2.0 kHz) & stronger sparkle; High volume -> rises & vanishes!
            const double vd       = static_cast<double>(v);
            const double shineFc  = 1150.0 * std::pow(5.6, std::pow(vd, 0.85));
            const double shineAmt = (1.0 - std::pow(vd, 0.78)) * 7.2;
            shineShelf.setTarget(CytomicSVF::Mode::HighShelf, shineFc, 0.62, shineAmt, forceUpdate);

            // Subtle Apollo chest resonance complementing MNA cap expansion
            apolloWarmth.setTarget(CytomicSVF::Mode::Bell, 235.0, 0.75, 2.0, forceUpdate);
        }

        if (forceUpdate || p.highFilter != last.highFilter || p.lowFilter != last.lowFilter)
            stepFilter.update(p.highFilter, p.lowFilter, forceUpdate);
        last = p;
        forceUpdate = false;
    }

    // Part A: Input -> JFET -> V1a -> MNA Tone Stack -> Volume/Shine -> V1b LNFB -> Shimmer
    // Returns post-V1b signal (authentic parallel Reverb Send tap point)
    inline float processPreFilter(float in, float railPre) noexcept
    {
        const float cleanIn = std::isfinite(in) ? in : 0.0f;

        // Analog tube thermal hiss + faint 60 Hz heater filament breath (~ -88 dBFS; zero when powered off)
        noiseSeed ^= noiseSeed << 13;
        noiseSeed ^= noiseSeed >> 17;
        noiseSeed ^= noiseSeed << 5;
        const float white = (static_cast<float>(noiseSeed & 0x00ffffffu) * (1.0f / 8388608.0f)) - 1.0f;
        const float nextHC = humCos * humDCos - humSin * humDSin;
        const float nextHS = humSin * humDCos + humCos * humDSin;
        humCos = nextHC; humSin = nextHS;
        if ((++humRenorm & 2047u) == 0u)
        {
            const float invM = 0.5f * (3.0f - (humCos * humCos + humSin * humSin));
            humCos *= invM; humSin *= invM;
        }
        const float microBreath = analogNoiseLPF.process(white) * 1.6e-4f + humSin * 4.5e-5f;

        const float safeIn  = inputGridLPF.process(std::clamp(cleanIn, -24.0f, 24.0f) + microBreath);

        // 1. Switchable High-Headroom JFET Input Boost
        const float fetMix   = fetMixSmooth.next();
        const float fetDrive = fetDriveSmooth.next();
        float x = safeIn;
        if (fetMix > 1.0e-5f)
        {
            fetWasActive = true;
            const float  fetIn  = fetHPF.process(safeIn) * fetDrive;
            constexpr double kFetHead    = 3.4;
            constexpr double kFetBias    = 0.14;
            constexpr double kFetBiasOff = 0.1390924479;
            constexpr double kFetNorm    = 1.0197283860;
            const double u         = static_cast<double>(fetIn) / kFetHead;
            const double fetShaped = (kFetHead * kFetNorm)
                                   * (static_cast<double>(adaaFet.process(u + kFetBias)) - kFetBiasOff);
            const float  fetOut    = fetDrainHPF.process(static_cast<float>(fetShaped));
            x = safeIn + fetMix * (fetOut - safeIn);
        }
        else if (fetWasActive)
        {
            fetHPF.reset();
            fetDrainHPF.reset();
            adaaFet.reset();
            fetWasActive = false;
        }

        // Smooth 100W 6L6GC chewy preamp voicing weight (0.0 = 150W high-headroom, 1.0 = 100W 6L6 touch-sensitive)
        const float m6 = mode6L6Smooth.next();

        // 2. V1a Direct-Grid 12AX7 Triode
        // 150W modes: huge 4.20 headroom; 100W 6L6 (#002) mode: lower-B+ chewy blues bias (2.40 headroom, warm H2)
        const float v1aDrive = 1.08f + 0.38f * m6;
        const float v1aHead  = 4.20f - 1.80f * m6;
        const float v1aAsym  = 0.032f + 0.055f * m6;
        const float v1aGrid  = 2.65f - 1.25f * m6;
        const float v1aOut   = 1.08f - 0.14f * m6;
        x = v1aStage.process(x, v1aDrive, v1aHead, v1aAsym, v1aGrid, v1aOut, railPre, false);

        // 3. Exact 6-Node Smooth MNA Tone Stack (Rock / True Ground-Lift PAB / Jazz Notch-Shift / Apollo)
        {
            float eq = toneStack.process(x);

            const float aMix = apolloMixSmooth.next();
            if (aMix > 1.0e-5f)
            {
                apolloWasActive = true;
                const float warm = apolloWarmth.process(eq);
                eq = eq + aMix * (warm - eq);
            }
            else if (apolloWasActive)
            {
                apolloWarmth.reset();
                apolloWasActive = false;
            }

            const float preShine = eq * volGainSmooth.next();
            const float sMix     = shineMixSmooth.next();
            if (sMix > 1.0e-5f)
            {
                shineWasActive = true;
                const float postShine = shineShelf.process(preShine);
                x = preShine + sMix * (postShine - preShine);
            }
            else
            {
                if (shineWasActive)
                {
                    shineShelf.reset();
                    shineWasActive = false;
                }
                x = preShine;
            }
        }

        // 4. V1b 12AX7 Triode + Switchable 220k LNFB Loop
        // 150W modes: stiff 24% LNFB clean authority; 100W 6L6 (#002) mode: release LNFB to 6% for singing blues breakup!
        {
            const float absX  = std::fabs(x);
            const float coeff = (absX > lnfbEnv) ? lnfbAtk : lnfbRel;
            lnfbEnv = coeff * lnfbEnv + (1.0f - coeff) * absX;

            const float lnfbDepth = 0.24f - 0.18f * m6;
            const float v1bDrive  = 1.32f + 0.62f * m6;
            const float v1bHead   = 3.10f - 1.30f * m6;
            const float v1bAsym   = 0.048f + 0.082f * m6;
            const float v1bGrid   = 2.25f - 1.15f * m6;
            const float v1bScale  = 1.18f - 0.42f * m6;

            const float v1bIn  = x - v1bFbState * lnfbDepth;
            const float v1bOut = v1bStage.process(v1bIn, v1bDrive, v1bHead, v1bAsym, v1bGrid, v1bScale, railPre, true);
            v1bFbState = lnfbBandLPF.process(v1bOut);

            const float envThresh = 1.85f - 0.65f * m6;
            const float smoothMix = std::clamp((lnfbEnv - envThresh) * 0.15f, 0.0f, 0.22f);
            const float damped    = lnfbSmoothLPF.process(v1bOut);
            x = v1bOut + smoothMix * (damped - v1bOut);
        }

        // 5. Fixed 1M // 33pF Shimmer + 100W 6L6 Chewy Midrange Contour
        x = voice6L6Body.process(x);
        return shimmerFilter.process(x);
    }

    // Part B: 11-Step Resonant High & Low Filters -> Dedicated V2 Filter Recovery Triode
    inline float processStepFiltersAndV2(float postV1b, float railPre) noexcept
    {
        const float x = stepFilter.process(postV1b);

        // Dedicated V2 12AX7 Filter Recovery Triode (ultra-linear in 150W modes; warm harmonic bloom in 100W 6L6 mode)
        const float m6 = mode6L6Smooth.current;
        return v2RecoveryStage.process(x,
                                       0.96f + 0.12f * m6,
                                       4.80f - 2.00f * m6,
                                       0.022f + 0.036f * m6,
                                       3.20f - 1.40f * m6,
                                       1.05f - 0.07f * m6,
                                       railPre, false);
    }

    // Convenience full preamp pass (for standalone tests)
    inline float processSample(float in, float railPre) noexcept
    {
        const float mid = processPreFilter(in, railPre);
        return processStepFiltersAndV2(mid, railPre);
    }

private:
    double    fs = 192000.0;
    AmpParams last;
    bool      forceUpdate     = true;
    bool      fetWasActive    = false;
    bool      apolloWasActive = false;
    bool      shineWasActive  = false;

    TptOnePole    inputGridLPF, analogNoiseLPF, fetHPF, fetDrainHPF, lnfbBandLPF;
    uint32_t      noiseSeed = 0x2468ace1u;
    uint32_t      humRenorm = 0u;
    float         humStep = 0.002f, humCos = 1.0f, humSin = 0.0f, humDCos = 1.0f, humDSin = 0.0f;
    TriodeStage   v1aStage, v1bStage, v2RecoveryStage;
    MnaToneStack  toneStack;
    MnaStepFilter stepFilter;
    CytomicSVF    shineShelf, apolloWarmth, lnfbSmoothLPF, shimmerFilter, voice6L6Body;
    AdaaTanh     adaaFet;

    OnePoleSmooth fetMixSmooth, fetDriveSmooth, volGainSmooth, shineMixSmooth, apolloMixSmooth, mode6L6Smooth;
    float lnfbAtk = 0.99f, lnfbRel = 0.999f;
    float lnfbEnv = 0.0f, v1bFbState = 0.0f;
};

// Authentic Triple-Topology Power Core (MK VII):
//   Mode 0 — 150W 6550A UL      : 40% Screen-Tap UL Feedback, Stiff 500V B+, 150W Bass Iron, Glassy Linear Knee
//   Mode 1 — 150W 6550A PENTODE : Disconnected Screen Tap, Lively B+ Sag, Raw 150W Blues-Rock Authority
//   Mode 2 — 100W 6L6GC (#002)  : Elastic 455V B+ Sag, Creamy 6L6GC Compression & H2 Sweetness, 100W Guitar Iron
class PowerCore
{
public:
    void prepare(double osRate) noexcept
    {
        fs = std::max(16000.0, osRate);

        ulScreenLPF.prepare(fs, 16500.0, false);
        reactLoadLPF.prepare(fs, 5500.0, false);
        otFluxLPF.prepare(fs, 95.0, false);
        otHfLeakLPF.prepare(fs, 16000.0, false);
        otSubTightHPF.prepare(fs, 24.0, true);
        outDcBlock.prepare(fs, 8.0, true);

        ulResPeak.prepare(fs);
        ulResPeak.setTarget(CytomicSVF::Mode::Bell, 96.0, 1.45, 3.2, true);
        ulMidDip.prepare(fs);
        ulMidDip.setTarget(CytomicSVF::Mode::Bell, 380.0, 1.15, -0.8, true);
        ulInductance.prepare(fs);
        ulInductance.setTarget(CytomicSVF::Mode::Bell, 3200.0, 0.80, 1.65, true);

        // Wideband GNFB LPF for generous ultrasonic phase/gain margin (GM > 7 dB)
        gnfbLPF.prepare(fs, std::min(42000.0, fs * 0.35), false);
        gnfbPresenceCut.prepare(fs);

        b1Atk   = static_cast<float>(std::exp(-1.0 / (0.006 * fs)));
        b1Rel   = static_cast<float>(std::exp(-1.0 / (0.075 * fs)));
        b2Coeff = static_cast<float>(std::exp(-1.0 / (0.020 * fs)));
        b3Coeff = static_cast<float>(std::exp(-1.0 / (0.050 * fs)));
        b4Coeff = static_cast<float>(std::exp(-1.0 / (0.095 * fs)));

        cfAtk  = static_cast<float>(std::exp(-1.0 / (0.0090 * fs)));
        cfRel  = static_cast<float>(std::exp(-1.0 / (0.048  * fs)));
        scrAtk     = static_cast<float>(std::exp(-1.0 / (0.004   * fs)));
        scrRel     = static_cast<float>(std::exp(-1.0 / (0.060   * fs)));
        scrInstAtk = static_cast<float>(std::exp(-1.0 / (0.00035 * fs)));
        scrInstRel = static_cast<float>(std::exp(-1.0 / (0.00320 * fs)));

        jaRelaxAlpha = 1.0 - std::exp(-1.0 / std::max(1.0, 0.000113 * fs));
        jaLeakCoeff  = std::exp(-1.0 / (0.065 * fs));

        const double wRip = 2.0 * kPi * 120.0 / fs; // 120 Hz Full-Wave Rectifier Ripple
        ripDCos = static_cast<float>(std::cos(wRip));
        ripDSin = static_cast<float>(std::sin(wRip));

        masterGainSmooth.prepare(fs, 0.012);
        ulWeightSmooth.prepare(fs, 0.015);
        mode6L6Smooth.prepare(fs, 0.015);
        reset();
        forceUpdate = true;
    }

    void reset() noexcept
    {
        ulScreenLPF.reset(); reactLoadLPF.reset(); otFluxLPF.reset(); otHfLeakLPF.reset(); otSubTightHPF.reset(); outDcBlock.reset();
        ulResPeak.reset(); ulMidDip.reset(); ulInductance.reset();
        gnfbLPF.reset(); gnfbPresenceCut.reset();

        adaaPiPos.reset();   adaaPiNeg.reset();
        adaaCfPos.reset();   adaaCfNeg.reset();
        adaa6550Pos.reset(); adaa6550Neg.reset();
        adaaOtFlux.reset();

        b1Sag = b2Sag = b3Sag = b4Sag = 0.0f;
        cfEnv = 0.0f;
        scrEnv = 0.0f;
        scrInstPos = scrInstNeg = 0.0f;
        otFbState = 0.0f;
        otPrevH   = 0.0f;
        otMirr    = 0.0f;
        ulScreenState  = 0.0f;
        reactLoadState = 0.0f;
        ripCos = 1.0f; ripSin = 0.0f; ripRenorm = 0u;
    }

    void sanitize() noexcept
    {
        ulScreenLPF.sanitize(); reactLoadLPF.sanitize(); otFluxLPF.sanitize(); otHfLeakLPF.sanitize(); otSubTightHPF.sanitize(); outDcBlock.sanitize();
        ulResPeak.sanitize(); ulMidDip.sanitize(); ulInductance.sanitize();
        gnfbLPF.sanitize(); gnfbPresenceCut.sanitize();

        b1Sag = flushDenormalF(b1Sag); b2Sag = flushDenormalF(b2Sag);
        b3Sag = flushDenormalF(b3Sag); b4Sag = flushDenormalF(b4Sag);
        cfEnv  = flushDenormalF(cfEnv);
        scrEnv     = flushDenormalF(scrEnv);
        scrInstPos = flushDenormalF(scrInstPos);
        scrInstNeg = flushDenormalF(scrInstNeg);
        otFbState      = flushDenormalF(otFbState);
        otPrevH        = flushDenormalF(otPrevH);
        otMirr         = flushDenormalF(otMirr);
        ulScreenState  = flushDenormalF(ulScreenState);
        reactLoadState = flushDenormalF(reactLoadState);
    }

    void updateParameters(const AmpParams& p) noexcept
    {
        const int mode = std::clamp(p.powerMode, 0, 2);
        const float m = std::clamp(p.master * 0.1f, 0.0f, 1.0f);
        const float targetMstGain = 3.90f * std::pow(m, 2.00f);
        const float targetUlW     = (mode == 0) ? 1.0f : 0.0f;
        const float target6L6W    = (mode == 2) ? 1.0f : 0.0f;

        if (forceUpdate)
        {
            masterGainSmooth.setImmediate(targetMstGain);
            ulWeightSmooth.setImmediate(targetUlW);
            mode6L6Smooth.setImmediate(target6L6W);
        }
        else
        {
            masterGainSmooth.setTarget(targetMstGain);
            ulWeightSmooth.setTarget(targetUlW);
            mode6L6Smooth.setTarget(target6L6W);
        }

        if (forceUpdate || p.presence != lastPresence || mode != lastPowerMode)
        {
            const double pr = std::clamp(static_cast<double>(p.presence) * 0.1, 0.0, 1.0);
            gnfbPresenceCut.setTarget(CytomicSVF::Mode::HighShelf, 2150.0, 0.70, -pr * 11.2, forceUpdate);

            // Reactive 4x12 speaker impedance (Bell inductance preserves ultrasonic GNFB gain margin)
            const double resHz   = (mode == 2) ? 98.0  : 96.0;
            const double resDb   = (mode == 0) ? 2.5   : (mode == 1 ? 3.2  : 3.6);
            const double midDb   = (mode == 2) ? -0.35 : -0.80;
            const double indHz   = (mode == 0) ? 3400. : (mode == 1 ? 3200. : 2900.);
            const double indDb   = (mode == 0) ? 1.15  : (mode == 1 ? 1.65 : 1.85);

            ulResPeak.setTarget(CytomicSVF::Mode::Bell, resHz, 1.45, resDb, forceUpdate);
            ulMidDip.setTarget(CytomicSVF::Mode::Bell, 380.0, 1.15, midDb, forceUpdate);
            ulInductance.setTarget(CytomicSVF::Mode::Bell, indHz, 0.80, indDb, forceUpdate);

            otSubTightHPF.setCutoff((mode == 2) ? 38.0 : 24.0, forceUpdate);
            otHfLeakLPF.setCutoff((mode == 2) ? 13000.0 : 16000.0, forceUpdate);

            lastPresence  = p.presence;
            lastPowerMode = mode;
        }
        forceUpdate = false;
    }

    inline float getRailPre() const noexcept
    {
        const float m6 = mode6L6Smooth.current;
        return 1.0f - std::clamp(b4Sag * (0.008f + 0.010f * m6), 0.0f, 0.015f + 0.020f * m6);
    }

    inline float processSample(float in) noexcept
    {
        if (!std::isfinite(in))
            in = 0.0f;

        // Smooth barycentric blend weights across the 3 power topologies (sum == 1.0 always!)
        const float wUL   = std::clamp(ulWeightSmooth.next(), 0.0f, 1.0f);
        const float w6L6  = std::clamp(mode6L6Smooth.next(),  0.0f, 1.0f);
        const float wPent = std::clamp(1.0f - wUL - w6L6,     0.0f, 1.0f);

        // Multi-Node B+1..B+4 Rail Stiffness:
        // UL: ultra-stiff 3.8% | PENT (#007): stiff 7.0% | 6L6 100W (#002): elastic blues-rock sag 17.5%
        const float maxB1Drop  = 0.038f * wUL + 0.070f * wPent + 0.175f * w6L6;
        const float maxB2Drop  = 0.032f * wUL + 0.075f * wPent + 0.195f * w6L6;
        const float b1Sens     = 0.018f * wUL + 0.034f * wPent + 0.078f * w6L6;
        const float b2Sens     = 0.016f * wUL + 0.040f * wPent + 0.088f * w6L6;

        // Current-Coupled 120 Hz Full-Wave Rectifier B+ Ripple
        const float nextRC = ripCos * ripDCos - ripSin * ripDSin;
        const float nextRS = ripSin * ripDCos + ripCos * ripDSin;
        ripCos = nextRC; ripSin = nextRS;
        if ((++ripRenorm & 2047u) == 0u)
        {
            const float invM = 0.5f * (3.0f - (ripCos * ripCos + ripSin * ripSin));
            ripCos *= invM; ripSin *= invM;
        }
        const float rippleWave  = ripSin + 0.26f * (2.0f * ripSin * ripCos);
        const float rippleLoad  = std::clamp(b1Sag * 0.55f, 0.0f, 1.0f);
        const float rippleDepth = (0.0045f * wUL + 0.0075f * wPent + 0.0145f * w6L6) * rippleLoad;
        const float rippleMod   = 1.0f - rippleDepth * rippleWave;

        const float railPower  = (1.0f - std::clamp(b1Sag * b1Sens, 0.0f, maxB1Drop)) * rippleMod;
        const float screenRail = (1.0f - std::clamp(b2Sag * b2Sens, 0.0f, maxB2Drop)) * (1.0f - 0.72f * rippleDepth * rippleWave);
        const float railPI     = 1.0f - std::clamp(b3Sag * (0.010f + 0.022f * w6L6), 0.0f, 0.020f + 0.035f * w6L6);

        // 1. Authentic Global NFB Summing @ LTP Phase Inverter Inverting Grid (~6.4..7.1 dB GNFB in 150W modes)
        const float fbRaw     = gnfbLPF.process(otFbState);
        const float fbShaped  = gnfbPresenceCut.process(fbRaw);
        const float gnfbDepth = 0.36f * wUL + 0.34f * wPent + 0.22f * w6L6;
        const float modeTrim  = 0.52f * wUL + 0.46f * wPent + 0.34f * w6L6;
        const float piIn      = (in * masterGainSmooth.next() * modeTrim - fbShaped * gnfbDepth) / railPI;

        // Pure ADAA-1 DC-Biased Differential LTP Phase Inverter (Zero Wavefolding)
        const double kPiHead = 4.30 * static_cast<double>(wUL + wPent) + 2.35 * static_cast<double>(w6L6);
        const double piU     = static_cast<double>(piIn) / kPiHead;
        const double piBiasP =  (0.08 + 0.07 * static_cast<double>(w6L6));
        const double piBiasN = -(0.06 + 0.06 * static_cast<double>(w6L6));
        const double piOffP  = std::tanh(piBiasP);
        const double piOffN  = std::tanh(piBiasN);
        const double piPos   = kPiHead * (static_cast<double>(adaaPiPos.process( piU + piBiasP)) - piOffP);
        const double piNeg   = kPiHead * (static_cast<double>(adaaPiNeg.process(-piU + piBiasN)) - piOffN);

        // 2. Stiff 12BH7 Dual Cathode Follower Driver (High-Transient Buffer in 150W; Bypassed in 100W 6L6)
        const float cfPeak   = static_cast<float>(0.5 * (std::fabs(piPos) + std::fabs(piNeg)));
        const float cfThresh = 0.95f * wUL + 0.85f * wPent + 0.56f * w6L6;
        const float cfEx     = std::max(0.0f, cfPeak - cfThresh);
        const float cfC      = (cfEx > cfEnv) ? cfAtk : cfRel;
        cfEnv = cfC * cfEnv + (1.0f - cfC) * cfEx;
        const double cfAmt  = 0.025 * static_cast<double>(wUL) + 0.040 * static_cast<double>(wPent) + 0.080 * static_cast<double>(w6L6);
        const double cfComp = 1.0 / (1.0 + cfAmt * static_cast<double>(cfEnv));

        const double kCfHead  = 3.85;
        const double cfPos    = (kCfHead * static_cast<double>(adaaCfPos.process((piPos * cfComp) / kCfHead))) * 0.97;
        const double cfNeg    = (kCfHead * static_cast<double>(adaaCfNeg.process((piNeg * cfComp) / kCfHead))) * 0.97;
        const double cfOut    = 0.5 * (cfPos - cfNeg);
        const double piDirect = 0.5 * (piPos - piNeg) * 1.15;
        const float  pwrIn    = static_cast<float>((1.0 - static_cast<double>(w6L6)) * cfOut
                                                 + static_cast<double>(w6L6) * piDirect) * railPI;

        // 3. Quad Power Stage: Calibrated Open-Loop Voltage Gain + Separated B+1 Plate & B+2 Screen gm
        const float scrDraw = std::max(0.0f, std::fabs(ulScreenState) - 0.48f);
        const float scrC    = (scrDraw > scrEnv) ? scrAtk : scrRel;
        scrEnv = scrC * scrEnv + (1.0f - scrC) * scrDraw;

        const float dynScreenTap = wUL * (0.14f + std::min(0.06f, scrEnv * 0.045f));
        const float ulDrive      = pwrIn - ulScreenState * dynScreenTap;

        const double openLoopDrive = 3.80 * static_cast<double>(wUL)
                                   + 3.85 * static_cast<double>(wPent)
                                   + 3.50 * static_cast<double>(w6L6);
        const double baseHead     = 3.45 * static_cast<double>(wUL)
                                  + 3.10 * static_cast<double>(wPent)
                                  + 1.45 * static_cast<double>(w6L6);
        const double pwrPlateHead = baseHead * static_cast<double>(railPower);
        const double screenDrive  = 0.25 + 0.75 * static_cast<double>(screenRail);
        const double sc           = (static_cast<double>(ulDrive) * openLoopDrive * screenDrive) / pwrPlateHead;

        // Authentic 6550A / 6L6GC knee + Elliptical Reactive Loadline + Instantaneous Screen Knee Collapse
        const double baseKneeT = 0.460 * static_cast<double>(wUL)
                               + 0.240 * static_cast<double>(wPent)
                               + 0.060 * static_cast<double>(w6L6);
        const double kPosGain  = 1.040 * static_cast<double>(wUL)
                               + 1.060 * static_cast<double>(wPent)
                               + 1.080 * static_cast<double>(w6L6);
        const double kNegGain  = 0.965 * static_cast<double>(wUL)
                               + 0.945 * static_cast<double>(wPent)
                               + 0.925 * static_cast<double>(w6L6);

        constexpr double kAbOverlapSq = 0.032;
        constexpr double kIdleHalf    = 0.0894427191;
        const double kBiasDc = AdaaLinearKnee::eval(kIdleHalf * kPosGain, baseKneeT)
                             - AdaaLinearKnee::eval(kIdleHalf * kNegGain, baseKneeT);
        const double rad  = std::sqrt(sc * sc + kAbOverlapSq);
        const double sPos = 0.5 * ( sc + rad);
        const double sNeg = 0.5 * (-sc + rad);

        // Reactive 4x12 speaker impedance deviation modulates instantaneous plate headroom (small-signal invariant!)
        const double reactCoupling = 0.24 * static_cast<double>(wUL)
                                   + 0.48 * static_cast<double>(wPent)
                                   + 0.62 * static_cast<double>(w6L6);
        const double reactNorm = std::clamp((static_cast<double>(reactLoadState) / std::max(0.25, pwrPlateHead)) * reactCoupling,
                                            -0.35, 0.35);
        const double headPos   = std::clamp(1.0 - reactNorm, 0.72, 1.22);
        const double headNeg   = std::clamp(1.0 + reactNorm, 0.72, 1.22);

        // Fast intra-cycle screen-grid current spike across R_g2 softens knee & adds chewy peak compression
        const double kneeOnset    = 0.30 + 0.45 * baseKneeT;
        const double kneeDropSens = 0.35 * static_cast<double>(wUL)
                                  + 0.58 * static_cast<double>(wPent)
                                  + 0.85 * static_cast<double>(w6L6);
        const double scrGmSens    = 0.08 * static_cast<double>(wUL)
                                  + 0.14 * static_cast<double>(wPent)
                                  + 0.22 * static_cast<double>(w6L6);

        const float exPos = static_cast<float>(std::clamp((sPos * kPosGain) / headPos - kneeOnset, 0.0, 2.0));
        const float exNeg = static_cast<float>(std::clamp((sNeg * kNegGain) / headNeg - kneeOnset, 0.0, 2.0));
        const float cPos  = (exPos > scrInstPos) ? scrInstAtk : scrInstRel;
        const float cNeg  = (exNeg > scrInstNeg) ? scrInstAtk : scrInstRel;
        scrInstPos = cPos * scrInstPos + (1.0f - cPos) * exPos;
        scrInstNeg = cNeg * scrInstNeg + (1.0f - cNeg) * exNeg;

        const double b2KneeDrop = (1.0 - static_cast<double>(screenRail))
                                * (0.40 * static_cast<double>(wUL)
                                 + 0.70 * static_cast<double>(wPent)
                                 + 0.90 * static_cast<double>(w6L6));
        const double kneePos = std::clamp(baseKneeT * (1.0 - std::clamp(static_cast<double>(scrInstPos) * kneeDropSens + b2KneeDrop, 0.0, 0.82)),
                                          0.02, 0.85);
        const double kneeNeg = std::clamp(baseKneeT * (1.0 - std::clamp(static_cast<double>(scrInstNeg) * kneeDropSens + b2KneeDrop, 0.0, 0.82)),
                                          0.02, 0.85);
        const double scrGmPos = 1.0 / (1.0 + static_cast<double>(scrInstPos) * scrGmSens);
        const double scrGmNeg = 1.0 / (1.0 + static_cast<double>(scrInstNeg) * scrGmSens);

        const double posBranch = static_cast<double>(adaa6550Pos.process((sPos * kPosGain * scrGmPos) / headPos, kneePos)) * headPos;
        const double negBranch = static_cast<double>(adaa6550Neg.process((sNeg * kNegGain * scrGmNeg) / headNeg, kneeNeg)) * headNeg;
        const float  pwrOut    = static_cast<float>((posBranch - negBranch - kBiasDc) * pwrPlateHead);
        ulScreenState          = ulScreenLPF.process(pwrOut * 0.40f);

        // Update B+1..B+4 RC Ladder from actual power-tube current demand
        const float pwrDraw = std::max(0.0f, std::fabs(pwrOut) - (0.95f * wUL + 0.85f * wPent + 0.42f * w6L6));
        const float b1C = (pwrDraw > b1Sag) ? b1Atk : b1Rel;
        b1Sag = b1C * b1Sag + (1.0f - b1C) * pwrDraw;
        b2Sag = b2Coeff * b2Sag + (1.0f - b2Coeff) * b1Sag;
        b3Sag = b3Coeff * b3Sag + (1.0f - b3Coeff) * b2Sag;
        b4Sag = b4Coeff * b4Sag + (1.0f - b4Coeff) * b3Sag;

        // 4. Output Transformer: Sample-Rate Invariant Jiles-Atherton Hysteresis
        const float lfFlux = otFluxLPF.process(pwrOut);
        const float hfPass = pwrOut - lfFlux;

        const double kOtScale = 0.35 * static_cast<double>(wUL + wPent) + 0.72 * static_cast<double>(w6L6);
        const double H  = static_cast<double>(lfFlux) * kOtScale;
        const double dH = H - static_cast<double>(otPrevH);
        otPrevH = static_cast<float>(H);

        const double mAn     = static_cast<double>(adaaOtFlux.process(H + 0.16 * static_cast<double>(otMirr)));
        const double dir     = (dH >= 0.0) ? 1.0 : -1.0;
        const double deltaM  = mAn - static_cast<double>(otMirr);
        const double pinStep = std::min(0.85, std::fabs(dH) * 6.5 + jaRelaxAlpha);
        const double dmIrr   = (dir * deltaM > 0.0) ? (deltaM * pinStep) : (deltaM * 0.08 * pinStep);
        otMirr = static_cast<float>(std::clamp((static_cast<double>(otMirr) + dmIrr) * jaLeakCoeff, -1.35, 1.35));

        const float lfSat    = static_cast<float>((0.72 * mAn + 0.28 * static_cast<double>(otMirr))) / static_cast<float>(kOtScale);
        const float otPreSpk = otHfLeakLPF.process(otSubTightHPF.process(lfSat + hfPass));

        // 5. Reactive 4x12 Speaker Impedance Inside Global NFB Loop + Loadline Feedback Capture + 8 Hz DC Blocker
        float otOut = ulResPeak.process(otPreSpk);
        otOut = ulMidDip.process(otOut);
        otOut = ulInductance.process(otOut);
        otFbState      = otOut;
        reactLoadState = reactLoadLPF.process(otOut - otPreSpk);

        return outDcBlock.process(otOut);
    }

private:
    double fs            = 192000.0;
    double jaRelaxAlpha  = 0.045;
    double jaLeakCoeff   = 0.9999;
    bool   forceUpdate   = true;
    float  lastPresence  = -1.0f;
    int    lastPowerMode = -1;

    TptOnePole ulScreenLPF, reactLoadLPF, otFluxLPF, otHfLeakLPF, otSubTightHPF, outDcBlock, gnfbLPF;
    CytomicSVF ulResPeak, ulMidDip, ulInductance, gnfbPresenceCut;

    AdaaTanh       adaaPiPos, adaaPiNeg, adaaCfPos, adaaCfNeg, adaaOtFlux;
    AdaaLinearKnee adaa6550Pos, adaa6550Neg;
    OnePoleSmooth  masterGainSmooth, ulWeightSmooth, mode6L6Smooth;

    float b1Atk = 0.99f, b1Rel = 0.999f;
    float b2Coeff = 0.995f, b3Coeff = 0.998f, b4Coeff = 0.999f;
    float b1Sag = 0.0f, b2Sag = 0.0f, b3Sag = 0.0f, b4Sag = 0.0f;
    float cfAtk = 0.99f, cfRel = 0.999f, cfEnv = 0.0f;
    float scrAtk = 0.99f, scrRel = 0.999f, scrEnv = 0.0f;
    float scrInstAtk = 0.98f, scrInstRel = 0.998f, scrInstPos = 0.0f, scrInstNeg = 0.0f;
    float otFbState = 0.0f, otPrevH = 0.0f, otMirr = 0.0f, ulScreenState = 0.0f, reactLoadState = 0.0f;
    float ripCos = 1.0f, ripSin = 0.0f, ripDCos = 1.0f, ripDSin = 0.0f;
    uint32_t ripRenorm = 0u;
};
} // namespace LunaticDSP

// =============================================================================
// 3. JUCE AUDIO PROCESSOR (SINGLE-PASS ADAPTIVE 4x/2x/1x OS + PARALLEL 1x SPRING + 4x12 CAB)
// =============================================================================
class LunaticToneMachineAudioProcessor : public juce::AudioProcessor
{
public:
    LunaticToneMachineAudioProcessor()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
          apvts(*this, nullptr, "PARAMS", createParameterLayout())
    {
        bypassParam = dynamic_cast<juce::AudioParameterBool*>(apvts.getParameter("bypass"));
        pBypass     = apvts.getRawParameterValue("bypass");
        pPowerOn    = apvts.getRawParameterValue("powerOn");
        pFetOn      = apvts.getRawParameterValue("fetOn");
        pFetGain    = apvts.getRawParameterValue("fetGain");
        pVolume     = apvts.getRawParameterValue("volume");
        pShine      = apvts.getRawParameterValue("shine");
        pApollo     = apvts.getRawParameterValue("apollo");
        pMode       = apvts.getRawParameterValue("mode");
        pTreble     = apvts.getRawParameterValue("treble");
        pMiddle     = apvts.getRawParameterValue("middle");
        pBass       = apvts.getRawParameterValue("bass");
        pHighFilter = apvts.getRawParameterValue("highFilter");
        pLowFilter  = apvts.getRawParameterValue("lowFilter");
        pRevSend    = apvts.getRawParameterValue("revSend");
        pRevReturn  = apvts.getRawParameterValue("revReturn");
        pMaster     = apvts.getRawParameterValue("master");
        pPresence   = apvts.getRawParameterValue("presence");
        pInputTrim  = apvts.getRawParameterValue("inputTrim");
        pPwrMode    = apvts.getRawParameterValue("pwrMode");
        pCabOn      = apvts.getRawParameterValue("cabOn");
        pOutVol     = apvts.getRawParameterValue("outVol");
    }

    ~LunaticToneMachineAudioProcessor() override = default;

    juce::AudioProcessorParameter* getBypassParameter() const override
    {
        return bypassParam;
    }

    void prepareToPlay(double sampleRate, int samplesPerBlock) override
    {
        const double baseFs = std::max(8000.0, sampleRate);
        preparedMaxBlockSize = std::max(samplesPerBlock, 2048);

        // Single-pass adaptive oversampling targeting ~176.4 / 192 kHz internal physical rate
        const size_t osFactor = (baseFs <= 60000.0)  ? 2u
                              : (baseFs <= 120000.0) ? 1u
                              : 0u;
        const size_t osMult = static_cast<size_t>(1u << osFactor);
        const double osRate = baseFs * static_cast<double>(osMult);
        useOversampling = (osFactor > 0u);

        if (useOversampling)
        {
            ampOversampler = std::make_unique<juce::dsp::Oversampling<float>>(
                1u, osFactor, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true, false);
            ampOversampler->initProcessing(static_cast<size_t>(preparedMaxBlockSize));
            ampOversampler->reset();
            reportedLatency = static_cast<int>(std::round(ampOversampler->getLatencyInSamples()));
        }
        else
        {
            ampOversampler.reset();
            reportedLatency = 0;
        }

        setLatencySamples(reportedLatency);

        // Latency-aligned dry delay buffer for click-free host bypass
        dryDelaySize = static_cast<size_t>(std::max(32, reportedLatency + 32));
        for (int ch = 0; ch < 2; ++ch)
        {
            dryDelayBuf[ch].assign(dryDelaySize, 0.0f);
            dryDelayWrite[ch] = 0;
        }
        dryScratch.setSize(2, preparedMaxBlockSize, false, true, true);
        monoWorkBuffer.setSize(1, preparedMaxBlockSize, false, true, true);

        preampCore.prepare(osRate);
        powerCore.prepare(osRate);
        reverb.prepare(baseFs);
        cabSim.prepare(baseFs);
        diDcGuard.prepare(baseFs, 20.0, true);

        inputTrimGain.reset(baseFs, 0.015);
        outVolGain.reset(baseFs, 0.015);
        powerSmooth.reset(baseFs, 0.020);
        bypassWetSmooth.reset(baseFs, 0.015);
        cabSwitchFade.reset(baseFs, 0.008);

        const bool isBypassed = pBypass->load() > 0.5f;
        const bool pwrOn      = (pPowerOn->load() > 0.5f) && !circuitTampered.load(std::memory_order_relaxed);
        const bool cabOn      = pCabOn->load() > 0.5f;

        inputTrimGain.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(pInputTrim->load()) * LunaticDSP::kInputRefCalibGain);
        outVolGain.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(pOutVol->load()));
        powerSmooth.setCurrentAndTargetValue(pwrOn ? 1.0f : 0.0f);
        bypassWetSmooth.setCurrentAndTargetValue(isBypassed ? 0.0f : 1.0f);
        cabSwitchFade.setCurrentAndTargetValue(1.0f);

        wasFullyBypassed = isBypassed;
        wasPoweredOff    = !pwrOn;
        stateInitialized = false;
        lastCabOnState   = cabOn;
        prevRevWet1x     = 0.0f;

        reverb.setControls(pRevSend->load() * 0.1f, pRevReturn->load() * 0.1f, true);
    }

    void releaseResources() override
    {
        if (ampOversampler != nullptr) ampOversampler->reset();
    }

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override
    {
        const auto outSet = layouts.getMainOutputChannelSet();
        if (outSet != juce::AudioChannelSet::mono() && outSet != juce::AudioChannelSet::stereo())
            return false;
        const auto inSet = layouts.getMainInputChannelSet();
        return inSet == juce::AudioChannelSet::mono() || inSet == juce::AudioChannelSet::stereo();
    }

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) override
    {
        juce::ignoreUnused(midiMessages);
        juce::ScopedNoDenormals noDenormals;

        const int totalSamples = buffer.getNumSamples();
        const int numInCh      = getTotalNumInputChannels();
        const int numOutCh     = getTotalNumOutputChannels();

        if (totalSamples <= 0 || numOutCh <= 0 || monoWorkBuffer.getNumSamples() <= 0 || dryScratch.getNumSamples() <= 0)
            return;

        // Zero-allocation chunking protects against variable / oversized host buffers
        const int maxChunk = std::min({ preparedMaxBlockSize, monoWorkBuffer.getNumSamples(), dryScratch.getNumSamples() });
        for (int offset = 0; offset < totalSamples; offset += maxChunk)
        {
            const int chunk = std::min(maxChunk, totalSamples - offset);
            processSubBlock(buffer, offset, chunk, numInCh, numOutCh);
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Lunatic Tone Machine"; }
    float getPreampMeter()    const noexcept { return uiPreampLevel.load(std::memory_order_relaxed); }
    float getPowerMeter()     const noexcept { return uiPowerLevel.load(std::memory_order_relaxed); }
    int   getPowerMode()      const noexcept { return pPwrMode != nullptr ? std::clamp(static_cast<int>(std::lround(pPwrMode->load())), 0, 2) : 0; }
    bool  isCircuitTampered() const noexcept { return circuitTampered.load(std::memory_order_relaxed); }
    void  setCircuitTampered(bool tampered) noexcept { circuitTampered.store(tampered, std::memory_order_relaxed); }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override
    {
        if (auto xml = apvts.copyState().createXml())
            copyXmlToBinary(*xml, destData);
    }

    void setStateInformation(const void* data, int sizeInBytes) override
    {
        if (auto xml = getXmlFromBinary(data, sizeInBytes))
            if (xml->hasTagName(apvts.state.getType()))
                apvts.replaceState(juce::ValueTree::fromXml(*xml));
    }

    juce::AudioProcessorValueTreeState apvts;

private:
    void resetAllDspStates() noexcept
    {
        preampCore.reset();
        powerCore.reset();
        reverb.reset();
        cabSim.reset();
        diDcGuard.reset();
        if (ampOversampler != nullptr) ampOversampler->reset();
        prevRevWet1x = 0.0f;
    }

    void processSubBlock(juce::AudioBuffer<float>& buffer, int startSample, int numSamples,
                         int numInCh, int numOutCh) noexcept
    {
        const int activeOutCh = std::min({ numOutCh, buffer.getNumChannels(), 2 });
        if (activeOutCh <= 0)
            return;

        for (int ch = activeOutCh; ch < std::min(numOutCh, buffer.getNumChannels()); ++ch)
            buffer.clear(ch, startSample, numSamples);

        // Latency-aligned dry delay buffer + entry NaN/Inf sanitization
        for (int ch = 0; ch < activeOutCh; ++ch)
        {
            const int srcCh  = (ch < numInCh && ch < buffer.getNumChannels()) ? ch : 0;
            const float* inP = (numInCh >= 1 && srcCh < buffer.getNumChannels())
                                 ? buffer.getReadPointer(srcCh, startSample) : nullptr;
            float* dryOutPtr = dryScratch.getWritePointer(ch);
            auto& dBuf       = dryDelayBuf[ch];
            size_t wIdx      = dryDelayWrite[ch];

            if (reportedLatency > 0 && dBuf.size() == dryDelaySize)
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    const float safeIn = (inP != nullptr && std::isfinite(inP[i])) ? inP[i] : 0.0f;
                    dBuf[wIdx] = safeIn;
                    const size_t rIdx = (wIdx + dryDelaySize - static_cast<size_t>(reportedLatency)) % dryDelaySize;
                    dryOutPtr[i] = dBuf[rIdx];
                    if (++wIdx >= dryDelaySize) wIdx = 0;
                }
            }
            else
            {
                for (int i = 0; i < numSamples; ++i)
                    dryOutPtr[i] = (inP != nullptr && std::isfinite(inP[i])) ? inP[i] : 0.0f;
            }
            dryDelayWrite[ch] = wIdx;
        }

        const bool isBypassed = pBypass->load() > 0.5f;
        bypassWetSmooth.setTargetValue(isBypassed ? 0.0f : 1.0f);

        // True Zero-CPU Host Bypass Path (Latency-Aligned Dry)
        if (isBypassed && !bypassWetSmooth.isSmoothing() && bypassWetSmooth.getCurrentValue() < 1.0e-4f)
        {
            if (!wasFullyBypassed)
            {
                resetAllDspStates();
                wasFullyBypassed = true;
            }
            uiPreampLevel.store(0.0f, std::memory_order_relaxed);
            uiPowerLevel.store(0.0f, std::memory_order_relaxed);
            for (int ch = 0; ch < activeOutCh; ++ch)
                buffer.copyFrom(ch, startSample, dryScratch, ch, 0, numSamples);
            return;
        }
        wasFullyBypassed = false;

        const bool powerOn = (pPowerOn->load() > 0.5f) && !circuitTampered.load(std::memory_order_relaxed);
        powerSmooth.setTargetValue(powerOn ? 1.0f : 0.0f);

        // True zero-CPU idle skip when Amp Power switch is OFF and ramp has settled
        if (!powerOn && !powerSmooth.isSmoothing() && powerSmooth.getCurrentValue() < 1.0e-5f)
        {
            if (!wasPoweredOff)
            {
                resetAllDspStates();
                wasPoweredOff = true;
            }
            uiPreampLevel.store(0.0f, std::memory_order_relaxed);
            uiPowerLevel.store(0.0f, std::memory_order_relaxed);

            float* out0       = buffer.getWritePointer(0, startSample);
            const float* dry0 = dryScratch.getReadPointer(0);
            float* out1       = (activeOutCh >= 2) ? buffer.getWritePointer(1, startSample) : nullptr;
            const float* dry1 = (activeOutCh >= 2) ? dryScratch.getReadPointer(1) : nullptr;

            for (int i = 0; i < numSamples; ++i)
            {
                const float dryMix = 1.0f - bypassWetSmooth.getNextValue();
                out0[i] = dry0[i] * dryMix;
                if (out1 != nullptr)
                    out1[i] = dry1[i] * dryMix;
            }
            return;
        }
        wasPoweredOff = false;

        const bool cabOn = pCabOn->load() > 0.5f;
        if (!stateInitialized || cabOn != lastCabOnState)
        {
            cabSim.reset();
            diDcGuard.reset();
            if (stateInitialized)
                cabSwitchFade.setCurrentAndTargetValue(0.0f);
            cabSwitchFade.setTargetValue(1.0f);
            stateInitialized = true;
            lastCabOnState   = cabOn;
        }

        inputTrimGain.setTargetValue(juce::Decibels::decibelsToGain(pInputTrim->load()) * LunaticDSP::kInputRefCalibGain);
        outVolGain.setTargetValue(juce::Decibels::decibelsToGain(pOutVol->load()));

        float* monoPtr = monoWorkBuffer.getWritePointer(0);
        if (numInCh >= 2 && buffer.getNumChannels() >= 2)
        {
            const float* inL = buffer.getReadPointer(0, startSample);
            const float* inR = buffer.getReadPointer(1, startSample);
            for (int i = 0; i < numSamples; ++i)
            {
                const float sL = std::isfinite(inL[i]) ? inL[i] : 0.0f;
                const float sR = std::isfinite(inR[i]) ? inR[i] : 0.0f;
                monoPtr[i] = 0.5f * (sL + sR) * inputTrimGain.getNextValue();
            }
        }
        else if (numInCh >= 1 && buffer.getNumChannels() >= 1)
        {
            const float* in0 = buffer.getReadPointer(0, startSample);
            for (int i = 0; i < numSamples; ++i)
            {
                const float s0 = std::isfinite(in0[i]) ? in0[i] : 0.0f;
                monoPtr[i] = s0 * inputTrimGain.getNextValue();
            }
        }
        else
        {
            std::fill(monoPtr, monoPtr + numSamples, 0.0f);
        }

        LunaticDSP::AmpParams p;
        p.fetOn      = pFetOn->load() > 0.5f;
        p.fetGain    = pFetGain->load();
        p.volume     = pVolume->load();
        p.shine      = pShine->load() > 0.5f;
        p.apollo     = pApollo->load() > 0.5f;
        p.mode       = static_cast<int>(std::lround(pMode->load()));
        p.treble     = pTreble->load();
        p.middle     = pMiddle->load();
        p.bass       = pBass->load();
        p.highFilter = static_cast<int>(std::lround(pHighFilter->load()));
        p.lowFilter  = static_cast<int>(std::lround(pLowFilter->load()));
        p.master     = pMaster->load();
        p.presence   = pPresence->load();
        p.powerMode  = std::clamp(static_cast<int>(std::lround(pPwrMode->load())), 0, 2);

        preampCore.updateParameters(p);
        powerCore.updateParameters(p);
        reverb.setControls(pRevSend->load() * 0.1f, pRevReturn->load() * 0.1f, false);

        const bool runReverb = !reverb.isIdle();

        juce::dsp::AudioBlock<float> monoBlock(
            monoWorkBuffer.getArrayOfWritePointers(), 1, static_cast<size_t>(numSamples));

        // 1..3. SINGLE-PASS OVERSAMPLED AMP CORE with Sample-Accurate B+4 Sag Sync
        float preBlockPeak = 0.0f;
        float pwrBlockPeak = 0.0f;

        auto runAmpChain = [&](float* ptr, size_t nOs) noexcept
        {
            const size_t nBase  = static_cast<size_t>(numSamples);
            const size_t osM    = (nBase > 0 && nOs >= nBase) ? (nOs / nBase) : 1u;
            const float  invOsM = 1.0f / static_cast<float>(osM);

            if (!runReverb)
            {
                prevRevWet1x = 0.0f;
                for (size_t b = 0; b < nBase; ++b)
                {
                    const float railPre = powerCore.getRailPre();
                    float* subPtr = ptr + b * osM;

                    for (size_t k = 0; k < osM; ++k)
                    {
                        const float postV1b = preampCore.processPreFilter(subPtr[k], railPre);
                        const float preOut  = preampCore.processStepFiltersAndV2(postV1b, railPre);
                        const float aPre = std::fabs(preOut);
                        if (aPre > preBlockPeak) preBlockPeak = aPre;

                        const float pwrOut = powerCore.processSample(preOut);
                        subPtr[k] = pwrOut;
                        const float aPwr = std::fabs(pwrOut);
                        if (aPwr > pwrBlockPeak) pwrBlockPeak = aPwr;
                    }
                }
                return;
            }

            // Sample-by-sample synchronized: V1b(OS) -> Parallel Reverb(1x) -> (+) Sum -> 11-Step Filters & V2(OS) -> PowerCore(OS)
            float postV1bOS[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (size_t b = 0; b < nBase; ++b)
            {
                const float railPre = powerCore.getRailPre();
                float* subPtr = ptr + b * osM;
                float tapSum  = 0.0f;

                for (size_t k = 0; k < osM; ++k)
                {
                    const float postV1b = preampCore.processPreFilter(subPtr[k], railPre);
                    tapSum += postV1b;
                    if (k < 4u)
                        postV1bOS[k] = postV1b;
                }

                const float w0 = prevRevWet1x;
                const float w1 = reverb.processWetOnly(tapSum * invOsM);
                prevRevWet1x   = w1;

                for (size_t k = 0; k < osM; ++k)
                {
                    const float frac   = static_cast<float>(k + 1u) * invOsM;
                    const float wet    = w0 + frac * (w1 - w0);
                    const float dryVal = (k < 4u) ? postV1bOS[k] : 0.0f;
                    const float preOut = preampCore.processStepFiltersAndV2(dryVal + wet, railPre);
                    const float aPre = std::fabs(preOut);
                    if (aPre > preBlockPeak) preBlockPeak = aPre;

                    const float pwrOut = powerCore.processSample(preOut);
                    subPtr[k] = pwrOut;
                    const float aPwr = std::fabs(pwrOut);
                    if (aPwr > pwrBlockPeak) pwrBlockPeak = aPwr;
                }
            }
        };

        if (useOversampling && ampOversampler != nullptr)
        {
            auto osBlock = ampOversampler->processSamplesUp(monoBlock);
            runAmpChain(osBlock.getChannelPointer(0), osBlock.getNumSamples());
            ampOversampler->processSamplesDown(monoBlock);
        }
        else
        {
            runAmpChain(monoPtr, static_cast<size_t>(numSamples));
        }

        uiPreampLevel.store(std::isfinite(preBlockPeak) ? std::min(preBlockPeak, 4.0f) : 0.0f, std::memory_order_relaxed);
        uiPowerLevel.store(std::isfinite(pwrBlockPeak)  ? std::min(pwrBlockPeak, 4.0f) : 0.0f, std::memory_order_relaxed);

        // 4. 1x Native Rate Dynamic 4x12 Cab (or Pure DI 20 Hz Guard) -> Master Out -> Host Bypass Blend
        float* out0       = buffer.getWritePointer(0, startSample);
        const float* dry0 = dryScratch.getReadPointer(0);
        float* out1       = (activeOutCh >= 2) ? buffer.getWritePointer(1, startSample) : nullptr;
        const float* dry1 = (activeOutCh >= 2) ? dryScratch.getReadPointer(1) : nullptr;

        for (int i = 0; i < numSamples; ++i)
        {
            const float dryPwr = monoPtr[i];
            const float sig    = cabOn ? cabSim.process(dryPwr) : diDcGuard.process(dryPwr);

            const float leveled = sig * outVolGain.getNextValue() * powerSmooth.getNextValue()
                                * cabSwitchFade.getNextValue() * 0.38f;
            const float ampOut  = LunaticDSP::transparentCeiling(leveled);

            const float wet    = bypassWetSmooth.getNextValue();
            const float dryMix = 1.0f - wet;

            const float y0 = dry0[i] * dryMix + ampOut * wet;
            out0[i] = std::isfinite(y0) ? y0 : 0.0f;

            if (out1 != nullptr)
            {
                const float y1 = dry1[i] * dryMix + ampOut * wet;
                out1[i] = std::isfinite(y1) ? y1 : 0.0f;
            }
        }

        preampCore.sanitize();
        powerCore.sanitize();
        reverb.sanitize();
        cabSim.sanitize();
        diDcGuard.sanitize();
    }

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout()
    {
        using LunaticCompat::makeParamID;
        std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

        params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("bypass"), "Bypass", false));
        params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("powerOn"), "Power", true));
        params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("fetOn"), "FET Input", false));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("fetGain"), "FET Gain", 0.0f, 10.0f, 4.5f));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("volume"), "Volume", 0.0f, 10.0f, 5.5f));
        params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("shine"), "Shine", false));
        params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("apollo"), "Apollo", false));
        params.push_back(std::make_unique<juce::AudioParameterChoice>(makeParamID("mode"), "Voicing",
                                                                      juce::StringArray { "Full", "Half", "Crescent" }, 0));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("treble"), "Treble", 0.0f, 10.0f, 5.5f));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("middle"), "Middle", 0.0f, 10.0f, 5.0f));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("bass"), "Bass", 0.0f, 10.0f, 5.5f));
        params.push_back(std::make_unique<juce::AudioParameterInt>(makeParamID("highFilter"), "High Filter", 1, 11, 3));
        params.push_back(std::make_unique<juce::AudioParameterInt>(makeParamID("lowFilter"), "Low Filter", 1, 11, 9));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("revSend"), "Reverb Send", 0.0f, 10.0f, 3.5f));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("revReturn"), "Reverb Return", 0.0f, 10.0f, 2.5f));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("master"), "Master", 0.0f, 10.0f, 6.0f));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("presence"), "Presence", 0.0f, 10.0f, 4.0f));

        // 1U Lunalator Companion Rack
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("inputTrim"), "Input Trim", -12.0f, 12.0f, 0.0f));
        params.push_back(std::make_unique<juce::AudioParameterChoice>(makeParamID("pwrMode"), "Power Mode",
                                                                      juce::StringArray { "150W UL", "150W Pentode", "100W 6L6" }, 1));
        params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("cabOn"), "Cab Sim", true));
        params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("outVol"), "Master Output", -24.0f, 12.0f, 0.0f));

        return { params.begin(), params.end() };
    }

    std::unique_ptr<juce::dsp::Oversampling<float>> ampOversampler;
    bool  useOversampling      = true;
    int   preparedMaxBlockSize = 2048;
    int   reportedLatency      = 0;
    bool  wasFullyBypassed     = false;
    bool  wasPoweredOff        = false;
    bool  stateInitialized     = false;
    bool  lastCabOnState       = true;
    float prevRevWet1x         = 0.0f;

    LunaticDSP::PreampCore           preampCore;
    LunaticDSP::PowerCore            powerCore;
    LunaticDSP::TubeSpringReverb     reverb;
    LunaticDSP::Closed4x12DynamicCab cabSim;
    LunaticDSP::TptOnePole           diDcGuard;

    std::vector<float>       dryDelayBuf[2];
    size_t                   dryDelaySize = 32;
    size_t                   dryDelayWrite[2] = { 0, 0 };
    juce::AudioBuffer<float> dryScratch;
    juce::AudioBuffer<float> monoWorkBuffer;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> inputTrimGain;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> outVolGain;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> powerSmooth;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> bypassWetSmooth;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> cabSwitchFade;

    juce::AudioParameterBool* bypassParam = nullptr;
    std::atomic<float>* pBypass     = nullptr;
    std::atomic<float>* pPowerOn    = nullptr;
    std::atomic<float>* pFetOn      = nullptr;
    std::atomic<float>* pFetGain    = nullptr;
    std::atomic<float>* pVolume     = nullptr;
    std::atomic<float>* pShine      = nullptr;
    std::atomic<float>* pApollo     = nullptr;
    std::atomic<float>* pMode       = nullptr;
    std::atomic<float>* pTreble     = nullptr;
    std::atomic<float>* pMiddle     = nullptr;
    std::atomic<float>* pBass       = nullptr;
    std::atomic<float>* pHighFilter = nullptr;
    std::atomic<float>* pLowFilter  = nullptr;
    std::atomic<float>* pRevSend    = nullptr;
    std::atomic<float>* pRevReturn  = nullptr;
    std::atomic<float>* pMaster     = nullptr;
    std::atomic<float>* pPresence   = nullptr;
    std::atomic<float>* pInputTrim  = nullptr;
    std::atomic<float>* pPwrMode    = nullptr;
    std::atomic<float>* pCabOn      = nullptr;
    std::atomic<float>* pOutVol     = nullptr;

    std::atomic<float> uiPreampLevel   { 0.0f };
    std::atomic<float> uiPowerLevel    { 0.0f };
    std::atomic<bool>  circuitTampered { false };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LunaticToneMachineAudioProcessor)
};

// 4. CUSTOM 3U STUDIO RACK UI COMPONENTS (1160 x 396)
// =============================================================================
namespace LunaticUI
{
constexpr uint32_t kSkyBright = 0xff7dd3fc;
constexpr uint32_t kSkyCore   = 0xff38bdf8;
constexpr uint32_t kSkyOff    = 0xff102533;
constexpr uint32_t kAmberHi   = 0xfff59e0b;

inline void drawHexNut(juce::Graphics& g, float cx, float cy, float radius)
{
    juce::Path hex;
    for (int i = 0; i < 6; ++i)
    {
        const float a = juce::MathConstants<float>::twoPi * (static_cast<float>(i) / 6.0f) + 0.5236f;
        const float px = cx + std::cos(a) * radius;
        const float py = cy + std::sin(a) * radius;
        if (i == 0) hex.startNewSubPath(px, py);
        else        hex.lineTo(px, py);
    }
    hex.closeSubPath();

    juce::ColourGradient nutGrad(juce::Colour(0xfff1f5f9), cx - radius, cy - radius,
                                 juce::Colour(0xff525b69), cx + radius, cy + radius, false);
    g.setGradientFill(nutGrad);
    g.fillPath(hex);
    g.setColour(juce::Colour(0xff1b1f26));
    g.strokePath(hex, juce::PathStrokeType(0.9f));
}

inline void drawSkyLed(juce::Graphics& g, float cx, float cy, float r, bool lit, uint32_t onCol = kSkyBright)
{
    g.setColour(juce::Colour(0xff0b0d10));
    g.fillEllipse(cx - r * 1.45f, cy - r * 1.45f, r * 2.9f, r * 2.9f);
    g.setColour(juce::Colour(0xff3c434f));
    g.drawEllipse(cx - r * 1.45f, cy - r * 1.45f, r * 2.9f, r * 2.9f, 0.8f);

    if (lit)
    {
        const auto c = juce::Colour(onCol);
        juce::ColourGradient glow(c.withAlpha(0.55f), cx, cy,
                                  c.withAlpha(0.0f), cx + r * 3.0f, cy + r * 3.0f, true);
        g.setGradientFill(glow);
        g.fillEllipse(cx - r * 3.0f, cy - r * 3.0f, r * 6.0f, r * 6.0f);
        g.setColour(c);
        g.fillEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f);
    }
    else
    {
        g.setColour(juce::Colour(kSkyOff));
        g.fillEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f);
    }
}

inline void drawChromeBatLever(juce::Graphics& g, float cx, float cy, int pos) // -1=up, 0=mid, +1=down
{
    drawHexNut(g, cx, cy, 7.6f);
    g.setColour(juce::Colour(0xff101318));
    g.fillEllipse(cx - 4.3f, cy - 4.3f, 8.6f, 8.6f);
    g.setColour(juce::Colour(0xff64748b));
    g.drawEllipse(cx - 4.3f, cy - 4.3f, 8.6f, 8.6f, 0.75f);

    if (pos == 0)
    {
        // Foreshortened 3D center chrome tip (facing viewer)
        g.setColour(juce::Colours::black.withAlpha(0.50f));
        g.fillEllipse(cx - 3.8f + 1.1f, cy - 3.8f + 1.4f, 7.6f, 7.6f);

        juce::ColourGradient cap(juce::Colours::white, cx - 2.2f, cy - 2.2f,
                                 juce::Colour(0xff475569), cx + 3.4f, cy + 3.4f, true);
        cap.addColour(0.45, juce::Colour(0xffcbd5e1));
        g.setGradientFill(cap);
        g.fillEllipse(cx - 4.2f, cy - 4.2f, 8.4f, 8.4f);

        g.setColour(juce::Colours::white.withAlpha(0.85f));
        g.fillEllipse(cx - 2.3f, cy - 2.4f, 2.5f, 2.0f);

        g.setColour(juce::Colour(0xff1e242d));
        g.drawEllipse(cx - 4.2f, cy - 4.2f, 8.4f, 8.4f, 0.85f);
        return;
    }

    const float dir  = (pos < 0) ? -1.0f : 1.0f;
    const float tipY = cy + dir * 14.5f;

    // Crisp tapered metallic chrome bat silhouette (narrow base -> wider rounded tip)
    juce::Path shaft;
    shaft.startNewSubPath(cx - 1.65f, cy);
    shaft.lineTo(cx - 2.75f, tipY);
    shaft.lineTo(cx + 2.75f, tipY);
    shaft.lineTo(cx + 1.65f, cy);
    shaft.closeSubPath();

    // Offset drop shadow
    g.setColour(juce::Colours::black.withAlpha(0.48f));
    g.fillPath(shaft, juce::AffineTransform::translation(1.6f, 1.8f));
    g.fillEllipse(cx - 3.2f + 1.6f, tipY - 3.2f + 1.8f, 6.4f, 6.4f);

    // Horizontal cylindrical chrome sheen across the tapered shaft
    juce::ColourGradient shaftGrad(juce::Colour(0xff64748b), cx - 3.0f, cy,
                                   juce::Colour(0xff334155), cx + 3.0f, cy, false);
    shaftGrad.addColour(0.28, juce::Colours::white);
    shaftGrad.addColour(0.55, juce::Colour(0xffcbd5e1));
    shaftGrad.addColour(0.82, juce::Colour(0xff475569));
    g.setGradientFill(shaftGrad);
    g.fillPath(shaft);

    // Crisp specular ridge along left chrome edge + dark contour rim
    g.setColour(juce::Colours::white.withAlpha(0.75f));
    g.drawLine(cx - 0.85f, cy + dir * 1.5f, cx - 1.25f, tipY - dir * 1.2f, 0.9f);
    g.setColour(juce::Colour(0xff1e242d));
    g.strokePath(shaft, juce::PathStrokeType(0.75f));

    // Polished spherical chrome tip ball
    juce::ColourGradient tipGrad(juce::Colours::white, cx - 1.8f, tipY - 1.8f,
                                 juce::Colour(0xff475569), cx + 3.0f, tipY + 3.0f, true);
    tipGrad.addColour(0.50, juce::Colour(0xffcbd5e1));
    g.setGradientFill(tipGrad);
    g.fillEllipse(cx - 3.25f, tipY - 3.25f, 6.5f, 6.5f);
    g.setColour(juce::Colours::white.withAlpha(0.85f));
    g.fillEllipse(cx - 1.8f, tipY - 1.9f, 2.0f, 1.6f);
    g.setColour(juce::Colour(0xff1e242d));
    g.drawEllipse(cx - 3.25f, tipY - 3.25f, 6.5f, 6.5f, 0.80f);
}

inline void drawRackBolt(juce::Graphics& g, float cx, float cy)
{
    g.setColour(juce::Colour(0xff101216));
    g.fillEllipse(cx - 7.4f, cy - 7.4f, 14.8f, 14.8f);
    g.setColour(juce::Colour(0xff343a44));
    g.drawEllipse(cx - 7.4f, cy - 7.4f, 14.8f, 14.8f, 0.8f);
    g.setColour(juce::Colour(0xff1d2129));
    g.fillEllipse(cx - 5.0f, cy - 5.0f, 10.0f, 10.0f);
    g.setColour(juce::Colour(0xff525b69));
    g.drawLine(cx - 2.6f, cy, cx + 2.6f, cy, 1.1f);
    g.drawLine(cx, cy - 2.6f, cx, cy + 2.6f, 1.1f);
}

inline void drawPanelHexScrew(juce::Graphics& g, float cx, float cy)
{
    g.setColour(juce::Colour(0xff1b1f26));
    g.fillEllipse(cx - 3.4f, cy - 3.4f, 6.8f, 6.8f);
    g.setColour(juce::Colour(0xff3d4552));
    g.drawEllipse(cx - 3.4f, cy - 3.4f, 6.8f, 6.8f, 0.7f);
    g.setColour(juce::Colour(0xff090a0d));
    g.fillEllipse(cx - 1.5f, cy - 1.5f, 3.0f, 3.0f);
}

inline void drawChromeJackSocket(juce::Graphics& g, float cx, float cy)
{
    g.setColour(juce::Colours::black.withAlpha(0.50f));
    g.fillEllipse(cx - 11.4f, cy - 10.6f, 24.4f, 24.4f);
    g.setColour(juce::Colour(0xff12151a));
    g.fillEllipse(cx - 11.8f, cy - 11.8f, 23.6f, 23.6f);
    g.setColour(juce::Colour(0xff4b5361));
    g.drawEllipse(cx - 11.8f, cy - 11.8f, 23.6f, 23.6f, 0.85f);
    drawHexNut(g, cx, cy, 9.8f);
    g.setColour(juce::Colour(0xff6c7584));
    g.fillEllipse(cx - 7.0f, cy - 7.0f, 14.0f, 14.0f);
    g.setColour(juce::Colour(0xff050608));
    g.fillEllipse(cx - 5.2f, cy - 5.2f, 10.4f, 10.4f);
    g.setColour(juce::Colour(0xff3b424d));
    g.drawEllipse(cx - 5.2f, cy - 5.2f, 10.4f, 10.4f, 0.7f);
}

// =============================================================================
// HIDDEN EASTER EGG: 2U INTERNAL CHASSIS X-RAY CUTAWAY RENDERER
// (Transformers + Filter Cap Bank + Hand-Wired Turret Board + Glowing 12AX7/12BH7/6550A Tubes)
// =============================================================================
inline void drawXRayChassisInterior(juce::Graphics& g,
                                    float alpha,
                                    float tubeWarmth,
                                    float preGlow,
                                    float pwrGlow,
                                    float animPhase,
                                    bool  powerOn,
                                    bool  goopBroken = false,
                                    bool  goopRepairedNotice = false,
                                    float goopIntegrity = 1.0f,
                                    float sparkFlash = 0.0f,
                                    int   powerMode = 0)
{
    if (alpha <= 0.002f)
        return;

    const float px = 48.0f;
    const float py = 6.0f;
    const float pw = 1064.0f;
    const float ph = 248.0f;

    g.saveState();
    g.reduceClipRegion(static_cast<int>(px), static_cast<int>(py),
                       static_cast<int>(pw), static_cast<int>(ph));

    // 1. Deep Brushed Raw-Aluminum Internal Chassis Cavity
    juce::ColourGradient cavityGrad(juce::Colour(0xff0d1015).withAlpha(alpha * 0.96f), px, py,
                                    juce::Colour(0xff171b23).withAlpha(alpha * 0.96f), px, py + ph, false);
    cavityGrad.addColour(0.55, juce::Colour(0xff12161d).withAlpha(alpha * 0.96f));
    g.setGradientFill(cavityGrad);
    g.fillRoundedRectangle(px, py, pw, ph, 2.0f);

    // Subtle chassis ventilation slots & metal grain lines
    g.setColour(juce::Colours::white.withAlpha(0.035f * alpha));
    for (float gy = py + 14.0f; gy < py + ph - 10.0f; gy += 6.0f)
        g.drawHorizontalLine(static_cast<int>(gy), px + 8.0f, px + pw - 8.0f);

    // Inner steel structural bulkhead rails
    g.setColour(juce::Colour(0xff2a313d).withAlpha(0.75f * alpha));
    g.fillRect(px + 6.0f, py + 24.0f, pw - 12.0f, 3.0f);
    g.fillRect(px + 6.0f, py + ph - 26.0f, pw - 12.0f, 3.0f);

    // 2. Twisted 6.3V Heater Filament Bus (Green/White braided pair along top rail)
    {
        juce::Path heaterA, heaterB;
        const float hy = py + 20.0f;
        heaterA.startNewSubPath(px + 130.0f, hy);
        heaterB.startNewSubPath(px + 130.0f, hy);
        for (float hx = px + 136.0f; hx <= px + 860.0f; hx += 8.0f)
        {
            const float wave = std::sin(hx * 0.28f) * 2.2f;
            heaterA.lineTo(hx, hy + wave);
            heaterB.lineTo(hx, hy - wave);
        }
        g.setColour(juce::Colour(0xff22c55e).withAlpha(0.50f * alpha));
        g.strokePath(heaterA, juce::PathStrokeType(1.4f));
        g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.42f * alpha));
        g.strokePath(heaterB, juce::PathStrokeType(1.2f));
    }

    // Helper: Heavy Laminated Iron Transformer (PT / OT / Choke)
    auto drawTransformer = [&](float tx, float ty, float tw, float th,
                               const juce::String& title, const juce::String& spec, bool verticalLams)
    {
        // Mounting flange & shadow
        g.setColour(juce::Colours::black.withAlpha(0.55f * alpha));
        g.fillRoundedRectangle(tx - 3.0f, ty + 3.0f, tw + 8.0f, th + 4.0f, 4.0f);

        // Dark cast end-bells
        juce::ColourGradient bellGrad(juce::Colour(0xff2e3440).withAlpha(alpha), tx, ty,
                                      juce::Colour(0xff101318).withAlpha(alpha), tx + tw, ty + th, false);
        g.setGradientFill(bellGrad);
        g.fillRoundedRectangle(tx, ty, tw, th, 4.0f);
        g.setColour(juce::Colour(0xff4c566a).withAlpha(0.85f * alpha));
        g.drawRoundedRectangle(tx, ty, tw, th, 4.0f, 1.1f);

        // Silicon-steel laminated core window
        const float ix = tx + 10.0f, iy = ty + 12.0f, iw = tw - 20.0f, ih = th - 24.0f;
        juce::ColourGradient coreGrad(juce::Colour(0xff3c4352).withAlpha(alpha), ix, iy,
                                      juce::Colour(0xff1c2028).withAlpha(alpha), ix, iy + ih, false);
        g.setGradientFill(coreGrad);
        g.fillRoundedRectangle(ix, iy, iw, ih, 2.0f);

        // Individual steel lamination lines
        g.setColour(juce::Colour(0xff0b0d11).withAlpha(0.60f * alpha));
        if (verticalLams)
        {
            for (float lx = ix + 3.0f; lx < ix + iw - 2.0f; lx += 3.2f)
                g.drawLine(lx, iy + 1.0f, lx, iy + ih - 1.0f, 0.8f);
        }
        else
        {
            for (float ly = iy + 3.0f; ly < iy + ih - 2.0f; ly += 3.2f)
                g.drawLine(ix + 1.0f, ly, ix + iw - 1.0f, ly, 0.8f);
        }

        // Copper winding peek band
        g.setColour(juce::Colour(0xffb45309).withAlpha(0.45f * alpha));
        g.fillRect(ix + 2.0f, iy + ih * 0.36f, iw - 4.0f, ih * 0.28f);
        g.setColour(juce::Colour(0xffd97706).withAlpha(0.32f * alpha));
        g.drawRect(ix + 2.0f, iy + ih * 0.36f, iw - 4.0f, ih * 0.28f, 0.7f);

        // 4 corner transformer mounting bolts
        for (float bx : { tx + 5.5f, tx + tw - 5.5f })
            for (float by : { ty + 5.5f, ty + th - 5.5f })
            {
                g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.75f * alpha));
                g.fillEllipse(bx - 2.2f, by - 2.2f, 4.4f, 4.4f);
            }

        // Stamped iron nameplate
        g.setColour(juce::Colour(0xff0b0d11).withAlpha(0.82f * alpha));
        g.fillRoundedRectangle(tx + 12.0f, ty + th * 0.5f - 12.0f, tw - 24.0f, 24.0f, 2.0f);
        g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.90f * alpha));
        g.setFont(LunaticCompat::makeFont(7.6f, true));
        g.drawText(title, static_cast<int>(tx + 8.0f), static_cast<int>(ty + th * 0.5f - 11.0f),
                   static_cast<int>(tw - 16.0f), 11, juce::Justification::centred);
        g.setColour(juce::Colour(kSkyBright).withAlpha(0.75f * alpha));
        g.setFont(LunaticCompat::makeFont(6.5f, true));
        g.drawText(spec, static_cast<int>(tx + 8.0f), static_cast<int>(ty + th * 0.5f),
                   static_cast<int>(tw - 16.0f), 11, juce::Justification::centred);
    };

    // 3. Left Iron: Massive 150W Power Transformer + 4H Filter Choke
    const bool is6L6  = (powerMode == 2);
    const bool isPent = (powerMode == 1);
    drawTransformer(px + 22.0f, py + 38.0f, 106.0f, 118.0f, is6L6 ? "PT-100VA" : "PT-150VA", is6L6 ? "455V 6L6 IRON" : "500V 150W IRON", false);
    drawTransformer(px + 30.0f, py + 166.0f, 90.0f, 46.0f, "CHOKE L1", "4H / 250mA", true);

    // 4. High-Voltage B+1..B+4 Filter Cap Bank (4 Blue Axial Electrolytic Canisters)
    {
        const float cx0 = px + 148.0f;
        const float cy0 = py + 40.0f;
        g.setColour(juce::Colour(0xff64748b).withAlpha(0.65f * alpha));
        g.setFont(LunaticCompat::makeFont(6.6f, true));
        g.drawText("B+1..B+4 FILTER BANK", static_cast<int>(cx0 - 4), static_cast<int>(cy0 - 12), 104, 10, juce::Justification::centredLeft);

        const std::array<const char*, 4> capLbls { "B+1 220uF", "B+2 100uF", "B+3 47uF", "B+4 47uF" };
        for (int i = 0; i < 4; ++i)
        {
            const float cy = cy0 + static_cast<float>(i) * 26.0f;
            // Lead wires
            g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.75f * alpha));
            g.drawLine(cx0 - 8.0f, cy + 9.0f, cx0 + 96.0f, cy + 9.0f, 1.4f);

            // Anodized blue electrolytic cylinder
            juce::ColourGradient capGrad(juce::Colour(0xff38bdf8).withAlpha(0.88f * alpha), cx0, cy,
                                         juce::Colour(0xff0c4a6e).withAlpha(0.95f * alpha), cx0, cy + 18.0f, false);
            g.setGradientFill(capGrad);
            g.fillRoundedRectangle(cx0, cy, 86.0f, 18.0f, 3.0f);
            g.setColour(juce::Colour(0xff082f49).withAlpha(0.90f * alpha));
            g.drawRoundedRectangle(cx0, cy, 86.0f, 18.0f, 3.0f, 0.9f);

            // Aluminum mounting clamp strap
            g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.65f * alpha));
            g.fillRect(cx0 + 38.0f, cy - 1.0f, 10.0f, 20.0f);

            g.setColour(juce::Colours::white.withAlpha(0.88f * alpha));
            g.setFont(LunaticCompat::makeFont(6.4f, true));
            g.drawText(capLbls[static_cast<size_t>(i)], static_cast<int>(cx0 + 4), static_cast<int>(cy + 3), 78, 12, juce::Justification::centredLeft);
        }

        // Solid-State Bridge Rectifier Diode Stack below filter caps
        const float rx0 = cx0;
        const float ry0 = py + 154.0f;
        g.setColour(juce::Colour(0xff1e242e).withAlpha(0.90f * alpha));
        g.fillRoundedRectangle(rx0, ry0, 86.0f, 54.0f, 2.5f);
        g.setColour(juce::Colour(0xff3b4454).withAlpha(0.75f * alpha));
        g.drawRoundedRectangle(rx0, ry0, 86.0f, 54.0f, 2.5f, 0.8f);
        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.75f * alpha));
        g.setFont(LunaticCompat::makeFont(6.2f, true));
        g.drawText("SS RECTIFIER + BIAS", static_cast<int>(rx0), static_cast<int>(ry0 + 3), 86, 10, juce::Justification::centred);
        for (int d = 0; d < 4; ++d)
        {
            const float dx = rx0 + 10.0f + static_cast<float>(d) * 18.0f;
            const float dy = ry0 + 20.0f;
            g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.70f * alpha));
            g.drawLine(dx + 5.0f, dy - 4.0f, dx + 5.0f, dy + 24.0f, 1.1f);
            g.setColour(juce::Colour(0xff0b0d11).withAlpha(alpha));
            g.fillRoundedRectangle(dx + 1.0f, dy + 2.0f, 8.0f, 16.0f, 1.5f);
            g.setColour(juce::Colour(0xffe2e8f0).withAlpha(0.85f * alpha));
            g.fillRect(dx + 1.5f, dy + 4.0f, 7.0f, 2.5f);
        }
    }

    // 5. Hand-Wired Phenolic Eyelet/Turret Preamp & Tone-Stack Board (Center)
    {
        const float bx = px + 258.0f;
        const float by = py + 114.0f;
        const float bw = 342.0f;
        const float bh = 98.0f;

        // Board shadow & warm phenolic G10 fiberglass substrate
        g.setColour(juce::Colours::black.withAlpha(0.50f * alpha));
        g.fillRoundedRectangle(bx + 3.0f, by + 4.0f, bw, bh, 3.0f);
        juce::ColourGradient boardGrad(juce::Colour(0xff4a321d).withAlpha(0.95f * alpha), bx, by,
                                       juce::Colour(0xff2e1e11).withAlpha(0.95f * alpha), bx, by + bh, false);
        g.setGradientFill(boardGrad);
        g.fillRoundedRectangle(bx, by, bw, bh, 3.0f);
        g.setColour(juce::Colour(0xff8c6239).withAlpha(0.70f * alpha));
        g.drawRoundedRectangle(bx, by, bw, bh, 3.0f, 1.0f);

        // Cloth-covered point-to-point wiring harness connecting board to tubes & controls
        auto drawWire = [&](float x1, float y1, float x2, float y2, uint32_t col)
        {
            juce::Path w;
            w.startNewSubPath(x1, y1);
            w.cubicTo(x1, (y1 + y2) * 0.5f, x2, (y1 + y2) * 0.5f, x2, y2);
            g.setColour(juce::Colour(col).withAlpha(0.72f * alpha));
            g.strokePath(w, juce::PathStrokeType(1.5f));
        };
        drawWire(px + 234.0f, py + 50.0f, bx + 16.0f,  by + 12.0f, 0xffef4444); // B+ red
        drawWire(px + 234.0f, py + 76.0f, bx + 120.0f, by + 12.0f, 0xfff59e0b); // B+ screen amber
        drawWire(bx + 46.0f,  by + 8.0f,  px + 308.0f, py + 84.0f, 0xff38bdf8); // V1a plate blue
        drawWire(bx + 150.0f, by + 8.0f,  px + 422.0f, py + 84.0f, 0xff38bdf8); // V1b/PI blue
        drawWire(bx + 266.0f, by + 8.0f,  px + 536.0f, py + 84.0f, 0xfffacc15); // 12BH7 CF yellow
        drawWire(bx + 324.0f, by + 48.0f, px + 650.0f, py + 104.0f, 0xff38bdf8); // CF -> 6550A grid
        drawWire(px + 855.0f, py + 112.0f, px + 920.0f, py + 106.0f, 0xffef4444); // 6550A -> OT primary

        // Brass eyelets along top & bottom edges of board + populated components
        const int numCols = 14;
        for (int c = 0; c < numCols; ++c)
        {
            const float ex  = bx + 18.0f + static_cast<float>(c) * 23.5f;
            const float ey1 = by + 13.0f;
            const float ey2 = by + bh - 13.0f;

            // Brass eyelets
            for (float ey : { ey1, ey2 })
            {
                g.setColour(juce::Colour(0xffd4af37).withAlpha(0.92f * alpha));
                g.fillEllipse(ex - 3.0f, ey - 3.0f, 6.0f, 6.0f);
                g.setColour(juce::Colour(0xff1a120a).withAlpha(alpha));
                g.fillEllipse(ex - 1.3f, ey - 1.3f, 2.6f, 2.6f);
            }

            // Component lead
            g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.75f * alpha));
            g.drawLine(ex, ey1 + 3.0f, ex, ey2 - 3.0f, 1.15f);

            const float midY = (ey1 + ey2) * 0.5f;
            if (c == 1 || c == 4 || c == 5 || c == 9 || c == 12)
            {
                // Orange-Drop / Polypropylene Tone Stack & Coupling Film Caps
                const uint32_t capCol = (c == 4 || c == 5) ? 0xffea580c : 0xffca8a04;
                g.setColour(juce::Colour(capCol).withAlpha(0.92f * alpha));
                g.fillRoundedRectangle(ex - 6.5f, midY - 15.0f, 13.0f, 30.0f, 4.5f);
                g.setColour(juce::Colours::white.withAlpha(0.24f * alpha));
                g.fillRoundedRectangle(ex - 4.0f, midY - 12.0f, 3.0f, 24.0f, 1.5f);
            }
            else if (c == 2 || c == 10)
            {
                // Small silver-mica / bypass cap
                g.setColour(juce::Colour(0xff60a5fa).withAlpha(0.88f * alpha));
                g.fillRoundedRectangle(ex - 5.0f, midY - 12.0f, 10.0f, 24.0f, 2.5f);
                g.setColour(juce::Colour(0xffe0f2fe).withAlpha(0.65f * alpha));
                g.fillRect(ex - 5.0f, midY - 8.0f, 10.0f, 2.5f);
            }
            else
            {
                // Carbon-film / metal-film resistors with color code bands
                const uint32_t bodyCol = (c % 2 == 0) ? 0xffd6b37c : 0xff7dd3fc;
                g.setColour(juce::Colour(bodyCol).withAlpha(0.92f * alpha));
                g.fillRoundedRectangle(ex - 4.0f, midY - 14.0f, 8.0f, 28.0f, 2.5f);

                const std::array<uint32_t, 3> bands {
                    (c % 3 == 0) ? 0xffb91c1c : 0xff92400e,
                    (c % 2 == 0) ? 0xff111827 : 0xff15803d,
                    0xfff59e0b
                };
                for (int b = 0; b < 3; ++b)
                {
                    g.setColour(juce::Colour(bands[static_cast<size_t>(b)]).withAlpha(0.95f * alpha));
                    g.fillRect(ex - 4.0f, midY - 9.0f + static_cast<float>(b) * 6.5f, 8.0f, 2.2f);
                }
            }
        }

        // Board legend silkscreen (middle-right intentionally obscured by hand-poured epoxy goop)
        g.setColour(juce::Colour(0xffe2c799).withAlpha(0.70f * alpha));
        g.setFont(LunaticCompat::makeFont(6.5f, true));
        g.drawText(juce::String::fromUTF8("MNA PASSIVE TONE STACK  \xc2\xb7  220K LNFB  \xc2\xb7  11-STEP RC FILTER BOARD"),
                   static_cast<int>(bx + 8.0f), static_cast<int>(by + bh - 12.0f),
                   static_cast<int>(bw - 16.0f), 10, juce::Justification::centred);

        // Authentic Boutique Hand-Poured Black Epoxy "Goop" over Core Secret Stage (LNFB + 11-Step Filter, cols 6..11)
        // Interactive Easter Egg: 1-click cracks the potting epoxy & kills the circuit (full mute); click again to re-goop & restore!
        {
            const float gx     = bx + 148.0f;
            const float gy     = by + 7.0f;
            const float intact = std::clamp(goopIntegrity, 0.0f, 1.0f);
            const float dmg    = 1.0f - intact;

            // A. Damaged / Charred Circuit Underlay (visible when epoxy seal is cracked)
            if (dmg > 0.01f)
            {
                // Scorched burn marks on phenolic G10 board
                juce::ColourGradient scorchA(juce::Colour(0xff070606).withAlpha(0.88f * dmg * alpha), gx + 54.0f, gy + 44.0f,
                                             juce::Colour(0xff1c1008).withAlpha(0.0f), gx + 106.0f, gy + 80.0f, true);
                g.setGradientFill(scorchA);
                g.fillEllipse(gx + 10.0f, gy + 10.0f, 92.0f, 68.0f);

                juce::ColourGradient scorchB(juce::Colour(0xff090707).withAlpha(0.82f * dmg * alpha), gx + 102.0f, gy + 46.0f,
                                             juce::Colour(0xff1c1008).withAlpha(0.0f), gx + 142.0f, gy + 74.0f, true);
                g.setGradientFill(scorchB);
                g.fillEllipse(gx + 64.0f, gy + 16.0f, 76.0f, 58.0f);

                // Snapped / bent component leads & blown resistor crack
                g.setColour(juce::Colour(0xffef4444).withAlpha(0.65f * dmg * alpha));
                g.drawLine(gx + 44.0f, gy + 24.0f, gx + 58.0f, gy + 40.0f, 1.5f);
                g.drawLine(gx + 66.0f, gy + 50.0f, gx + 56.0f, gy + 68.0f, 1.5f);
                g.setColour(juce::Colour(0xffe2e8f0).withAlpha(0.85f * dmg * alpha));
                g.drawLine(gx + 88.0f, gy + 20.0f, gx + 96.0f, gy + 38.0f, 1.3f);
                g.drawLine(gx + 104.0f, gy + 52.0f, gx + 92.0f, gy + 70.0f, 1.3f);

                // Cracked jagged black epoxy shards left around the torn edges
                auto drawShard = [&](float sx0, float sy0, float sx1, float sy1, float sx2, float sy2, float sx3, float sy3)
                {
                    juce::Path sh;
                    sh.startNewSubPath(gx + sx0, gy + sy0);
                    sh.lineTo(gx + sx1, gy + sy1);
                    sh.lineTo(gx + sx2, gy + sy2);
                    sh.lineTo(gx + sx3, gy + sy3);
                    sh.closeSubPath();
                    g.setColour(juce::Colour(0xff0c0e12).withAlpha(0.95f * dmg * alpha));
                    g.fillPath(sh);
                    g.setColour(juce::Colour(0xff475569).withAlpha(0.60f * dmg * alpha));
                    g.strokePath(sh, juce::PathStrokeType(0.8f));
                };
                drawShard(4.0f, 12.0f, 26.0f, 4.0f, 30.0f, 24.0f, 10.0f, 34.0f);
                drawShard(116.0f, 4.0f, 142.0f, 16.0f, 136.0f, 36.0f, 118.0f, 22.0f);
                drawShard(8.0f, 64.0f, 32.0f, 70.0f, 24.0f, 84.0f, 2.0f, 76.0f);
                drawShard(112.0f, 66.0f, 144.0f, 60.0f, 140.0f, 82.0f, 108.0f, 84.0f);

                // Rising magic-smoke wisps drifting upward from the snapped core
                for (int sm = 0; sm < 3; ++sm)
                {
                    const float phase = std::fmod(animPhase * 0.22f + static_cast<float>(sm) * 0.33f, 1.0f);
                    const float smX   = gx + 54.0f + static_cast<float>(sm) * 24.0f + std::sin(animPhase * 0.7f + static_cast<float>(sm) * 2.1f) * 6.5f;
                    const float smY   = gy + 44.0f - phase * 42.0f;
                    const float smR   = 5.0f + phase * 11.0f;
                    const float smA   = std::sin(phase * juce::MathConstants<float>::pi) * 0.26f * dmg * alpha;
                    juce::ColourGradient wisp(juce::Colour(0xffcbd5e1).withAlpha(smA), smX, smY,
                                              juce::Colour(0xff94a3b8).withAlpha(0.0f), smX + smR, smY + smR, true);
                    g.setGradientFill(wisp);
                    g.fillEllipse(smX - smR, smY - smR, smR * 2.0f, smR * 2.0f);
                }

                // Brief electrical short-circuit spark flash right on break
                if (sparkFlash > 0.01f)
                {
                    juce::ColourGradient spark(juce::Colour(0xfffff7ed).withAlpha(0.92f * sparkFlash * alpha), gx + 74.0f, gy + 44.0f,
                                               juce::Colour(0xffef4444).withAlpha(0.0f), gx + 128.0f, gy + 82.0f, true);
                    g.setGradientFill(spark);
                    g.fillEllipse(gx + 20.0f, gy + 6.0f, 108.0f, 76.0f);
                }

                // Clear warning badge on broken core so users know how to re-goop
                const float pulse = 0.68f + 0.32f * std::sin(animPhase * 1.4f);
                g.setColour(juce::Colour(0xff140a0a).withAlpha(0.84f * dmg * alpha));
                g.fillRoundedRectangle(gx + 22.0f, gy + 34.0f, 104.0f, 20.0f, 2.5f);
                g.setColour(juce::Colour(0xffef4444).withAlpha(0.75f * pulse * dmg * alpha));
                g.drawRoundedRectangle(gx + 22.0f, gy + 34.0f, 104.0f, 20.0f, 2.5f, 0.9f);
                g.setColour(juce::Colour(0xfffca5a5).withAlpha(0.95f * dmg * alpha));
                g.setFont(LunaticCompat::makeFont(5.8f, true));
                g.drawText(juce::String::fromUTF8("BROKEN \xc2\xb7 CLICK TO RE-GOOP"),
                           static_cast<int>(gx + 22.0f), static_cast<int>(gy + 39.0f), 104, 10, juce::Justification::centred);
            }

            // B. Intact / Re-Pouring Glossy Obsidian Black Epoxy Puddle
            if (intact > 0.01f)
            {
                const float ga = alpha * intact;
                juce::Path goop;
                goop.startNewSubPath(gx + 8.0f, gy + 10.0f);
                goop.cubicTo(gx + 26.0f,  gy - 4.0f,  gx + 58.0f,  gy + 5.0f,  gx + 84.0f,  gy + 1.0f);
                goop.cubicTo(gx + 112.0f, gy - 3.0f,  gx + 134.0f, gy + 3.0f,  gx + 142.0f, gy + 16.0f);
                goop.cubicTo(gx + 150.0f, gy + 30.0f, gx + 144.0f, gy + 50.0f, gx + 147.0f, gy + 66.0f);
                goop.cubicTo(gx + 149.0f, gy + 79.0f, gx + 136.0f, gy + 88.0f, gx + 118.0f, gy + 84.0f);
                goop.cubicTo(gx + 104.0f, gy + 81.0f, gx + 96.0f,  gy + 91.0f, gx + 80.0f,  gy + 87.0f);
                goop.cubicTo(gx + 64.0f,  gy + 83.0f, gx + 48.0f,  gy + 89.0f, gx + 30.0f,  gy + 84.0f);
                goop.cubicTo(gx + 12.0f,  gy + 80.0f, gx - 3.0f,   gy + 72.0f, gx + 1.0f,   gy + 54.0f);
                goop.cubicTo(gx + 4.0f,   gy + 38.0f, gx - 5.0f,   gy + 22.0f, gx + 8.0f,   gy + 10.0f);
                goop.closeSubPath();

                juce::Path drip;
                drip.addEllipse(gx + 11.0f, gy + 82.0f, 11.0f, 7.5f);

                g.setColour(juce::Colours::black.withAlpha(0.62f * ga));
                g.fillPath(goop, juce::AffineTransform::translation(2.5f, 3.5f));
                g.fillPath(drip, juce::AffineTransform::translation(1.5f, 2.0f));

                juce::ColourGradient goopGrad(juce::Colour(0xff232730).withAlpha(0.98f * ga), gx + 28.0f, gy + 6.0f,
                                              juce::Colour(0xff050608).withAlpha(0.99f * ga), gx + 125.0f, gy + 84.0f, false);
                goopGrad.addColour(0.35, juce::Colour(0xff101318).withAlpha(0.99f * ga));
                goopGrad.addColour(0.75, juce::Colour(0xff08090c).withAlpha(0.99f * ga));
                g.setGradientFill(goopGrad);
                g.fillPath(goop);
                g.fillPath(drip);

                for (const auto& bump : std::array<std::array<float, 4>, 4> {{
                         {{ gx + 22.0f, gy + 24.0f, 18.0f, 34.0f }},
                         {{ gx + 54.0f, gy + 20.0f, 22.0f, 40.0f }},
                         {{ gx + 88.0f, gy + 23.0f, 20.0f, 36.0f }},
                         {{ gx + 116.0f, gy + 26.0f, 16.0f, 32.0f }}
                     }})
                {
                    juce::ColourGradient mound(juce::Colour(0xff2f3542).withAlpha(0.42f * ga), bump[0] + 4.0f, bump[1] + 5.0f,
                                               juce::Colour(0xff060709).withAlpha(0.0f), bump[0] + bump[2], bump[1] + bump[3], true);
                    g.setGradientFill(mound);
                    g.fillEllipse(bump[0], bump[1], bump[2], bump[3]);
                }

                juce::Path glossTop;
                glossTop.startNewSubPath(gx + 14.0f, gy + 15.0f);
                glossTop.cubicTo(gx + 34.0f, gy + 4.0f, gx + 62.0f, gy + 11.0f, gx + 88.0f, gy + 8.0f);
                glossTop.cubicTo(gx + 108.0f, gy + 6.0f, gx + 124.0f, gy + 9.0f, gx + 134.0f, gy + 19.0f);
                g.setColour(juce::Colours::white.withAlpha(0.24f * ga));
                g.strokePath(glossTop, juce::PathStrokeType(1.9f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

                juce::Path glossSide;
                glossSide.startNewSubPath(gx + 7.0f, gy + 32.0f);
                glossSide.cubicTo(gx + 4.0f, gy + 46.0f, gx + 6.0f, gy + 61.0f, gx + 16.0f, gy + 72.0f);
                g.setColour(juce::Colours::white.withAlpha(0.14f * ga));
                g.strokePath(glossSide, juce::PathStrokeType(1.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

                g.setColour(juce::Colours::white.withAlpha(0.22f * ga));
                g.fillEllipse(gx + 13.5f, gy + 83.8f, 3.6f, 1.8f);
                g.setColour(juce::Colour(0xff3a4252).withAlpha(0.45f * ga));
                g.strokePath(goop, juce::PathStrokeType(0.85f));
                g.strokePath(drip, juce::PathStrokeType(0.70f));

                g.setColour(juce::Colours::white.withAlpha((goopRepairedNotice ? 0.34f : 0.14f) * ga));
                g.setFont(LunaticCompat::makeFont(5.8f, true));
                g.drawText("POTTED CORE", static_cast<int>(gx + 36.0f), static_cast<int>(gy + 40.0f), 74, 10, juce::Justification::centred);
            }
        }
    }

    // 6. Vacuum Tube Renderer (Dynamic Audio-Reactive Filament & Plate Glow)
    const float shimmer = 0.94f + 0.06f * std::sin(animPhase * 3.1f);
    const float warm = tubeWarmth * shimmer;

    auto drawPreampTube = [&](float cx, float cy, const juce::String& name, float signalGlow)
    {
        const float glowAmt = std::clamp(warm * (0.55f + signalGlow * 0.65f), 0.0f, 1.25f);
        // Socket ring
        g.setColour(juce::Colour(0xff1e242e).withAlpha(alpha));
        g.fillEllipse(cx - 18.0f, cy - 18.0f, 36.0f, 36.0f);
        g.setColour(juce::Colour(0xff64748b).withAlpha(0.80f * alpha));
        g.drawEllipse(cx - 18.0f, cy - 18.0f, 36.0f, 36.0f, 1.1f);

        // Glass envelope
        juce::ColourGradient glass(juce::Colour(0xff334155).withAlpha(0.60f * alpha), cx - 10.0f, cy - 10.0f,
                                   juce::Colour(0xff0b0d11).withAlpha(0.92f * alpha), cx + 12.0f, cy + 12.0f, true);
        g.setGradientFill(glass);
        g.fillEllipse(cx - 13.0f, cy - 13.0f, 26.0f, 26.0f);

        // Warm orange cathode/heater glow
        if (glowAmt > 0.01f)
        {
            juce::ColourGradient halo(juce::Colour(0xffff7b1a).withAlpha(0.62f * glowAmt * alpha), cx, cy,
                                      juce::Colour(0xffff5500).withAlpha(0.0f), cx + 22.0f, cy + 22.0f, true);
            g.setGradientFill(halo);
            g.fillEllipse(cx - 22.0f, cy - 22.0f, 44.0f, 44.0f);

            g.setColour(juce::Colour(0xffffd166).withAlpha(std::min(1.0f, glowAmt) * alpha));
            g.fillEllipse(cx - 4.2f, cy - 2.6f, 3.2f, 5.2f);
            g.fillEllipse(cx + 1.0f, cy - 2.6f, 3.2f, 5.2f);
        }

        // Glass specular rim
        g.setColour(juce::Colours::white.withAlpha(0.28f * alpha));
        g.drawEllipse(cx - 12.0f, cy - 12.0f, 24.0f, 24.0f, 0.8f);

        g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.85f * alpha));
        g.setFont(LunaticCompat::makeFont(6.6f, true));
        g.drawText(name, static_cast<int>(cx - 34.0f), static_cast<int>(cy + 20.0f), 68, 11, juce::Justification::centred);
    };

    drawPreampTube(px + 308.0f, py + 62.0f, "V1  12AX7A", preGlow);
    drawPreampTube(px + 422.0f, py + 62.0f, "V2  12AX7 PI", preGlow * 0.9f + pwrGlow * 0.3f);
    drawPreampTube(px + 536.0f, py + 62.0f, is6L6 ? "V3  CF BYPASS" : "V3  12BH7 CF", is6L6 ? 0.0f : (pwrGlow * 0.85f));

    // 7. Matched Quad Power Tubes (Bulky 6550A Bottles in 150W modes / Slimmer 6L6GC Bottles in 100W mode)
    const std::array<const char*, 4> pwrTubeNames6550 { "V4 6550A", "V5 6550A", "V6 6550A", "V7 6550A" };
    const std::array<const char*, 4> pwrTubeNames6L6  { "V4 6L6GC", "V5 6L6GC", "V6 6L6GC", "V7 6L6GC" };
    const auto& pwrTubeNames = is6L6 ? pwrTubeNames6L6 : pwrTubeNames6550;
    for (int i = 0; i < 4; ++i)
    {
        const float cx = px + 656.0f + static_cast<float>(i) * 62.0f;
        const float cy = py + 114.0f;
        const float bw = is6L6 ? 33.0f : 42.0f;
        const float bh = is6L6 ? 108.0f : 114.0f;

        const float orangeAmt = std::clamp(warm * ((is6L6 ? 0.88f : (isPent ? 0.74f : 0.62f)) + pwrGlow * 0.60f), 0.0f, 1.35f);
        const float blueAmt   = std::clamp(warm * ((is6L6 ? 0.12f : (isPent ? 0.18f : 0.28f)) + pwrGlow * 0.88f), 0.0f, 1.35f);

        // Ambient 6550A sky-blue glass fluorescence + orange core bloom
        if (warm > 0.01f)
        {
            juce::ColourGradient blueHalo(juce::Colour(kSkyCore).withAlpha(0.30f * blueAmt * alpha), cx, cy - 6.0f,
                                          juce::Colour(kSkyCore).withAlpha(0.0f), cx + 38.0f, cy + 44.0f, true);
            g.setGradientFill(blueHalo);
            g.fillEllipse(cx - 36.0f, cy - 48.0f, 72.0f, 96.0f);
        }

        // Octal black bakelite base
        g.setColour(juce::Colour(0xff0b0d11).withAlpha(alpha));
        g.fillRoundedRectangle(cx - 17.0f, cy + 36.0f, 34.0f, 20.0f, 2.5f);
        g.setColour(juce::Colour(0xff475569).withAlpha(0.80f * alpha));
        g.drawRoundedRectangle(cx - 17.0f, cy + 36.0f, 34.0f, 20.0f, 2.5f, 0.9f);
        g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.40f * alpha));
        g.fillRect(cx - 16.0f, cy + 34.0f, 32.0f, 3.0f);

        // Classic coke-bottle / straight-sided 6550A glass envelope
        juce::ColourGradient bottleGrad(juce::Colour(0xff334155).withAlpha(0.45f * alpha), cx - bw * 0.5f, cy,
                                        juce::Colour(0xff0a0c10).withAlpha(0.85f * alpha), cx + bw * 0.5f, cy, false);
        g.setGradientFill(bottleGrad);
        g.fillRoundedRectangle(cx - bw * 0.5f, cy - bh * 0.5f + 4.0f, bw, bh - 24.0f, 14.0f);

        // Chrome silver getter flash at dome top
        juce::ColourGradient getter(juce::Colour(0xff94a3b8).withAlpha(0.55f * alpha), cx, cy - bh * 0.5f + 4.0f,
                                    juce::Colour(0xff1e293b).withAlpha(0.0f), cx, cy - bh * 0.5f + 22.0f, false);
        g.setGradientFill(getter);
        g.fillRoundedRectangle(cx - bw * 0.44f, cy - bh * 0.5f + 5.0f, bw * 0.88f, 18.0f, 11.0f);

        // Internal dark-grey anode plate structure + mica spacers
        g.setColour(juce::Colour(0xff1f242d).withAlpha(0.92f * alpha));
        g.fillRoundedRectangle(cx - 12.0f, cy - 26.0f, 24.0f, 52.0f, 2.0f);
        g.setColour(juce::Colour(0xff475569).withAlpha(0.75f * alpha));
        g.drawRoundedRectangle(cx - 12.0f, cy - 26.0f, 24.0f, 52.0f, 2.0f, 0.8f);
        g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.45f * alpha));
        g.drawHorizontalLine(static_cast<int>(cy - 28.0f), cx - 15.0f, cx + 15.0f);
        g.drawHorizontalLine(static_cast<int>(cy + 28.0f), cx - 15.0f, cx + 15.0f);

        // Glowing tungsten heaters (top & bottom mica apertures) + blue inner glass edge glow
        if (warm > 0.01f)
        {
            juce::ColourGradient coreGlow(juce::Colour(0xffff8c1a).withAlpha(0.85f * orangeAmt * alpha), cx, cy - 29.0f,
                                          juce::Colour(0xffff4500).withAlpha(0.0f), cx + 14.0f, cy - 15.0f, true);
            g.setGradientFill(coreGlow);
            g.fillEllipse(cx - 14.0f, cy - 38.0f, 28.0f, 20.0f);
            g.fillEllipse(cx - 14.0f, cy + 18.0f, 28.0f, 18.0f);

            g.setColour(juce::Colour(0xffffe082).withAlpha(std::min(1.0f, orangeAmt) * alpha));
            g.fillEllipse(cx - 4.0f, cy - 31.0f, 8.0f, 4.5f);
            g.fillEllipse(cx - 4.0f, cy + 25.0f, 8.0f, 4.5f);

            // Signature 6550A blue fluorescence hugging the glass wall when driven
            g.setColour(juce::Colour(kSkyBright).withAlpha(0.32f * blueAmt * alpha));
            g.drawRoundedRectangle(cx - bw * 0.5f + 2.0f, cy - bh * 0.5f + 6.0f, bw - 4.0f, bh - 28.0f, 12.5f, 1.4f);
        }

        // Glass outline & vertical highlight reflection
        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.42f * alpha));
        g.drawRoundedRectangle(cx - bw * 0.5f, cy - bh * 0.5f + 4.0f, bw, bh - 24.0f, 14.0f, 0.95f);
        g.setColour(juce::Colours::white.withAlpha(0.24f * alpha));
        g.drawLine(cx - bw * 0.34f, cy - 34.0f, cx - bw * 0.34f, cy + 22.0f, 1.8f);

        g.setColour(juce::Colour(0xffcbd5e1).withAlpha(0.85f * alpha));
        g.setFont(LunaticCompat::makeFont(6.7f, true));
        g.drawText(pwrTubeNames[static_cast<size_t>(i)], static_cast<int>(cx - 28.0f), static_cast<int>(cy + 62.0f),
                   56, 12, juce::Justification::centred);
    }

    // 8. Far-Right Iron: Massive 150W Ultra-Linear Output Transformer (40% Screen Taps)
    drawTransformer(px + 914.0f, py + 38.0f, 124.0f, 120.0f,
                    is6L6 ? "OT-100G" : (isPent ? "OT-150P" : "OT-150UL"),
                    is6L6 ? "100W 6L6 IRON" : (isPent ? "PENTODE MODE" : "40% SCREEN TAP"), false);

    // 9. Boutique Hand-Inscribed Builder Plaque / Secret Chassis Note (under OT)
    {
        const float sx = px + 894.0f;
        const float sy = py + 168.0f;
        const float sw = 154.0f;
        const float sh = 46.0f;

        const bool ampAlive = powerOn && !goopBroken;
        g.setColour(juce::Colour(goopBroken ? 0xff220d0e : 0xff181d26).withAlpha(0.94f * alpha));
        g.fillRoundedRectangle(sx, sy, sw, sh, 2.5f);
        g.setColour(juce::Colour(goopBroken ? 0xffef4444 : kSkyCore).withAlpha((goopBroken ? 0.72f : 0.40f) * alpha));
        g.drawRoundedRectangle(sx, sy, sw, sh, 2.5f, 0.95f);

        g.setColour(juce::Colour(goopBroken ? 0xfff87171 : kSkyBright).withAlpha(0.95f * alpha));
        g.setFont(LunaticCompat::makeFont(7.2f, true));
        g.drawText(goopBroken ? juce::String::fromUTF8("WARRANTY VOID  \xc2\xb7  HANDS OFF")
                              : (is6L6 ? juce::String::fromUTF8("CHASSIS #002-L  \xc2\xb7  6L6 VOICE")
                                       : juce::String::fromUTF8("CHASSIS #007-L  \xc2\xb7  HAND-TUNED")),
                   static_cast<int>(sx + 4.0f), static_cast<int>(sy + 5.0f),
                   static_cast<int>(sw - 8.0f), 11, juce::Justification::centred);

        g.setColour(goopBroken ? juce::Colour(0xfffecaca).withAlpha(0.90f * alpha)
                               : (goopRepairedNotice ? juce::Colour(kSkyBright).withAlpha(0.96f * alpha)
                                                     : juce::Colour(0xffe2e8f0).withAlpha(0.78f * alpha)));
        g.setFont(LunaticCompat::makeFont(6.5f, goopBroken || goopRepairedNotice));
        g.drawText(goopBroken ? juce::String::fromUTF8("CIRCUIT DESTROYED \xc2\xb7 MUTED")
                              : (goopRepairedNotice ? juce::String::fromUTF8("RE-GOOPED \xc2\xb7 DON'T TOUCH IT")
                                                    : juce::String::fromUTF8("NO SHORTCUTS \xc2\xb7 PURE HEADROOM")),
                   static_cast<int>(sx + 4.0f), static_cast<int>(sy + 18.0f),
                   static_cast<int>(sw - 8.0f), 11, juce::Justification::centred);

        const float liveBPlus = ampAlive ? ((is6L6 ? 452.0f : 498.0f) - pwrGlow * (is6L6 ? 34.0f : (isPent ? 24.0f : 16.0f))) : 0.0f;
        const juce::String telemetry = goopBroken
            ? juce::String::fromUTF8("B+ 0V   \xc2\xb7   RE-GOOP TO FIX")
            : ("B+ " + juce::String(static_cast<int>(std::round(liveBPlus))) + juce::String::fromUTF8("V   \xc2\xb7   ")
               + (ampAlive ? "HEATER 6.3V" : "STANDBY"));
        g.setColour(juce::Colour(goopBroken ? 0xffef4444 : 0xfff59e0b).withAlpha(0.90f * alpha));
        g.setFont(LunaticCompat::makeFont(6.4f, true));
        g.drawText(telemetry, static_cast<int>(sx + 4.0f), static_cast<int>(sy + 31.0f),
                   static_cast<int>(sw - 8.0f), 11, juce::Justification::centred);
    }

    // 10. Top Banner inside X-Ray Mode
    g.setColour(juce::Colour(kSkyBright).withAlpha(0.72f * alpha));
    g.setFont(LunaticCompat::makeFont(7.4f, true));
    g.drawText(is6L6 ? juce::String::fromUTF8("SERVICE BENCH VIEW  \xc2\xb7  100W 6L6GC INTERNAL LAYOUT")
                     : (isPent ? juce::String::fromUTF8("SERVICE BENCH VIEW  \xc2\xb7  150W PENTODE INTERNAL LAYOUT")
                               : juce::String::fromUTF8("SERVICE BENCH VIEW  \xc2\xb7  150W ULTRA-LINEAR INTERNAL LAYOUT")),
               static_cast<int>(px + 22.0f), static_cast<int>(py + 5.0f), 420, 13, juce::Justification::centredLeft);

    g.restoreState();
}

} // namespace LunaticUI

// Vintage Witch-Hat Skirted Aluminum & Fluted Black Cone LookAndFeel
class LunaticRackLookAndFeel : public juce::LookAndFeel_V4
{
public:
    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPos, float rotaryStartAngle, float rotaryEndAngle,
                          juce::Slider& slider) override
    {
        const float cx = static_cast<float>(x) + static_cast<float>(width) * 0.5f;
        const float cy = static_cast<float>(y) + static_cast<float>(height) * 0.5f;
        const bool compact   = static_cast<bool>(slider.getProperties().getWithDefault("compact", false));
        const bool isStepped = static_cast<bool>(slider.getProperties().getWithDefault("stepped", false));
        const bool isDb      = static_cast<bool>(slider.getProperties().getWithDefault("isDb", false));

        const float sc      = compact ? 0.86f : 1.0f;
        const float skirtR  = 18.6f * sc;
        const float barrelR = 12.2f * sc;
        const float capR    = 9.0f  * sc;
        const float rInner  = compact ? 19.2f : 22.2f;
        const float rOuter  = compact ? 21.8f : 25.0f;
        const float rDot    = compact ? 20.4f : 23.4f;
        const float angle   = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

        // Radial precision ticks
        for (int i = 0; i <= 10; ++i)
        {
            const float frac = static_cast<float>(i) / 10.0f;
            const float a = rotaryStartAngle + frac * (rotaryEndAngle - rotaryStartAngle);
            const float dx = std::sin(a);
            const float dy = -std::cos(a);
            const bool major = (i == 0 || i == 5 || i == 10);

            if (isStepped)
            {
                const float dr = major ? 1.45f : 1.05f;
                g.setColour(major ? juce::Colour(0xffcbd5e1) : juce::Colour(0xff7a8596));
                g.fillEllipse(cx + dx * rDot - dr, cy + dy * rDot - dr, dr * 2.0f, dr * 2.0f);
            }
            else
            {
                g.setColour(major ? juce::Colour(0xffcbd5e1) : juce::Colour(0xff6f7a8b));
                g.drawLine(cx + dx * rInner, cy + dy * rInner,
                           cx + dx * (major ? rOuter + 1.2f : rOuter),
                           cy + dy * (major ? rOuter + 1.2f : rOuter),
                           major ? 1.25f : 0.85f);
            }
        }

        if (isDb)
        {
            const int minDb = static_cast<int>(std::round(slider.getMinimum()));
            const int maxDb = static_cast<int>(std::round(slider.getMaximum()));
            g.setFont(LunaticCompat::makeFont(7.0f, true));
            g.setColour(juce::Colour(0xff7c8798));
            g.drawText(juce::String(minDb), static_cast<int>(cx - 48), static_cast<int>(cy + 10), 22, 12, juce::Justification::centredRight);
            g.drawText("+" + juce::String(maxDb), static_cast<int>(cx + 26), static_cast<int>(cy + 10), 24, 12, juce::Justification::centredLeft);
            g.setColour(juce::Colour(0xffcbd5e1));
            g.drawText("0dB", static_cast<int>(cx - 14), static_cast<int>(cy - 33), 28, 12, juce::Justification::centred);
        }

        // Cast shadow
        g.setColour(juce::Colours::black.withAlpha(0.58f));
        g.fillEllipse(cx - skirtR + 1.4f * sc, cy - skirtR + 2.8f * sc, skirtR * 2.0f, skirtR * 2.0f);

        // Brushed Aluminum Hat Skirt Base
        juce::ColourGradient skirtGrad(juce::Colour(0xfff8fafc), cx - skirtR, cy - skirtR,
                                       juce::Colour(0xff475569), cx + skirtR, cy + skirtR, false);
        skirtGrad.addColour(0.32, juce::Colour(0xffcbd5e1));
        skirtGrad.addColour(0.66, juce::Colour(0xff7c8594));
        g.setGradientFill(skirtGrad);
        g.fillEllipse(cx - skirtR, cy - skirtR, skirtR * 2.0f, skirtR * 2.0f);
        g.setColour(juce::Colour(0xff1e242d));
        g.drawEllipse(cx - skirtR, cy - skirtR, skirtR * 2.0f, skirtR * 2.0f, 0.9f);
        g.setColour(juce::Colours::white.withAlpha(0.45f));
        g.drawEllipse(cx - (skirtR - 0.8f * sc), cy - (skirtR - 0.8f * sc),
                      (skirtR - 0.8f * sc) * 2.0f, (skirtR - 0.8f * sc) * 2.0f, 0.65f);

        // Rotating Skirt Pointer Line
        juce::Path ptr;
        ptr.addRectangle(-1.15f * sc, -skirtR + 0.3f * sc, 2.3f * sc, (skirtR - barrelR) + 0.8f * sc);
        ptr.applyTransform(juce::AffineTransform::rotation(angle).translated(cx, cy));
        g.setColour(juce::Colour(0xff0b0d11));
        g.fillPath(ptr);

        // Fluted Black Cone Center Barrel
        constexpr int ribs = 24;
        juce::Path fluted;
        for (int i = 0; i < ribs * 2; ++i)
        {
            const float a = angle + juce::MathConstants<float>::twoPi * (static_cast<float>(i) / static_cast<float>(ribs * 2));
            const float rr = (i % 2 == 0) ? barrelR : (barrelR * 0.935f);
            const float px = cx + std::sin(a) * rr;
            const float py = cy - std::cos(a) * rr;
            if (i == 0) fluted.startNewSubPath(px, py);
            else        fluted.lineTo(px, py);
        }
        fluted.closeSubPath();

        juce::ColourGradient coneGrad(juce::Colour(0xff3c4350), cx, cy - barrelR,
                                      juce::Colour(0xff0b0d11), cx, cy + barrelR, false);
        g.setGradientFill(coneGrad);
        g.fillPath(fluted);
        g.setColour(juce::Colour(0xff060709));
        g.strokePath(fluted, juce::PathStrokeType(0.8f));

        // Subtle rib highlights
        g.setColour(juce::Colour(0xff475569).withAlpha(0.45f));
        for (int i = 0; i < ribs; ++i)
        {
            const float a = angle + juce::MathConstants<float>::twoPi * (static_cast<float>(i) / static_cast<float>(ribs));
            const float sx = std::sin(a);
            const float sy = -std::cos(a);
            g.drawLine(cx + sx * (capR + 0.3f * sc), cy + sy * (capR + 0.3f * sc),
                       cx + sx * (barrelR - 0.3f * sc), cy + sy * (barrelR - 0.3f * sc), 0.65f * sc);
        }

        // Black Bezel Rim & Spun-Aluminum Top Insert Cap
        g.setColour(juce::Colour(0xff0d0f13));
        g.fillEllipse(cx - (capR + 1.0f * sc), cy - (capR + 1.0f * sc),
                      (capR + 1.0f * sc) * 2.0f, (capR + 1.0f * sc) * 2.0f);

        juce::ColourGradient capGrad(juce::Colours::white, cx - capR, cy - capR,
                                     juce::Colour(0xff64748b), cx + capR, cy + capR, false);
        capGrad.addColour(0.48, juce::Colour(0xffcbd5e1));
        g.setGradientFill(capGrad);
        g.fillEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f);
        g.setColour(juce::Colour(0xff334155));
        g.drawEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f, 0.7f);
    }
};

// Stacked FET / NORMAL 1/4" Jacks with Animated Right-Angle ("ㄱ자") Pancake Cable Plug
class RightAngleInputJackSelector : public juce::Component, private juce::Timer
{
public:
    RightAngleInputJackSelector(juce::RangedAudioParameter& fetParam,
                                std::function<bool()> isPowerOnFn,
                                std::function<void(bool)> onFetChangedFn)
        : isPowerOn(std::move(isPowerOnFn)),
          onFetChanged(std::move(onFetChangedFn)),
          attachment(fetParam, [this](float v)
                     {
                         fetSelected = (v > 0.5f);
                         targetPos = fetSelected ? 0.0f : 1.0f;
                         if (onFetChanged) onFetChanged(fetSelected);
                         startTimerHz(60);
                         repaint();
                     }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
        animPos = targetPos;
        stopTimer();
    }

    ~RightAngleInputJackSelector() override
    {
        stopTimer();
    }

    void paint(juce::Graphics& g) override
    {
        const float cx    = 97.0f;
        const float fetY  = 48.0f;
        const float normY = 118.0f;
        const bool pwr    = isPowerOn ? isPowerOn() : true;

        drawSocket(g, cx, fetY, fetSelected, pwr, "FET");
        drawSocket(g, cx, normY, !fetSelected, pwr, "NORMAL");

        const float py    = fetY + animPos * (normY - fetY);
        const float scale = 1.0f + liftAmt * 0.14f;
        const float px    = cx - liftAmt * 12.0f;

        const float startX = px - 52.0f * scale;
        juce::Path cable;
        cable.startNewSubPath(startX, py);
        cable.cubicTo(startX - 42.0f, py + 6.0f, startX - 46.0f, 168.0f, startX - 18.0f, 356.0f);

        // High-visibility studio cable (drop shadow + slate outer rim + dark core + crisp silver-blue specular ridge)
        g.setColour(juce::Colours::black.withAlpha(0.58f));
        g.strokePath(cable, juce::PathStrokeType(10.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded),
                     juce::AffineTransform::translation(4.0f, 7.0f));
        g.setColour(juce::Colour(0xff526075).withAlpha(0.82f));
        g.strokePath(cable, juce::PathStrokeType(8.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(juce::Colour(0xff181d26));
        g.strokePath(cable, juce::PathStrokeType(6.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.62f));
        g.strokePath(cable, juce::PathStrokeType(1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded),
                     juce::AffineTransform::translation(-1.3f, -0.6f));

        g.saveState();
        g.addTransform(juce::AffineTransform::scale(scale).translated(px, py));

        g.setColour(juce::Colours::black.withAlpha(0.58f));
        g.fillEllipse(-15.0f + liftAmt * 8.0f, -12.0f + liftAmt * 10.0f, 36.0f, 34.0f);

        juce::Path boot;
        boot.startNewSubPath(-34.0f, -5.5f);
        boot.lineTo(-54.0f, -4.5f);
        boot.lineTo(-54.0f, 4.5f);
        boot.lineTo(-34.0f, 5.5f);
        boot.closeSubPath();
        g.setColour(juce::Colour(0xff171a21));
        g.fillPath(boot);
        g.setColour(juce::Colour(0xff3d4554));
        for (float rx : { -49.0f, -44.0f, -39.0f })
            g.drawLine(rx, -4.2f, rx, 4.2f, 1.0f);

        juce::ColourGradient barrelGrad(juce::Colour(0xff3a414d), -36.0f, -8.5f,
                                        juce::Colour(0xff111419), -36.0f, 8.5f, false);
        g.setGradientFill(barrelGrad);
        g.fillRoundedRectangle(-36.0f, -8.5f, 26.0f, 17.0f, 2.5f);
        g.setColour(juce::Colour(0xff090b0f));
        g.drawRoundedRectangle(-36.0f, -8.5f, 26.0f, 17.0f, 2.5f, 0.9f);
        g.setColour(juce::Colour(0xffcbd5e1));
        g.fillRoundedRectangle(-33.0f, -8.0f, 3.2f, 16.0f, 0.6f);

        juce::ColourGradient capGrad(juce::Colour(0xff64748b), -10.0f, -10.0f,
                                     juce::Colour(0xff0f131a), 14.0f, 14.0f, true);
        capGrad.addColour(0.45, juce::Colour(0xff2c3340));
        g.setGradientFill(capGrad);
        g.fillEllipse(-16.5f, -16.5f, 33.0f, 33.0f);
        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.75f));
        g.drawEllipse(-16.5f, -16.5f, 33.0f, 33.0f, 1.25f);

        g.setColour(juce::Colour(0xff181c22));
        g.fillEllipse(-11.4f, -11.4f, 22.8f, 22.8f);
        g.setColour(juce::Colour(0xff38404d));
        g.drawEllipse(-11.4f, -11.4f, 22.8f, 22.8f, 0.75f);

        g.setColour(juce::Colour(0xff0b0d11));
        g.fillEllipse(-2.8f, -2.8f, 5.6f, 5.6f);
        g.setColour(juce::Colour(LunaticUI::kSkyCore).withAlpha(0.85f));
        g.fillEllipse(-9.7f, -1.5f, 3.0f, 3.0f);

        g.restoreState();
    }

    bool hitTest(int x, int y) override
    {
        return (x >= 36 && y <= 165);
    }

    void mouseDown(const juce::MouseEvent& e) override
    {
        if (e.x < 36 || e.y > 165) return;
        const bool clickedTop = (e.y < 83);
        if ((clickedTop && fetSelected) || (!clickedTop && !fetSelected))
            attachment.setValueAsCompleteGesture(fetSelected ? 0.0f : 1.0f);
        else
            attachment.setValueAsCompleteGesture(clickedTop ? 1.0f : 0.0f);
    }

private:
    void timerCallback() override
    {
        const float diff = targetPos - animPos;
        if (std::fabs(diff) < 0.015f)
        {
            animPos = targetPos;
            liftAmt = 0.0f;
            stopTimer();
        }
        else
        {
            animPos += diff * 0.24f;
            liftAmt = std::sin(juce::jlimit(0.0f, 1.0f, std::fabs(animPos - targetPos)) * juce::MathConstants<float>::pi);
        }
        repaint();
    }

    void drawSocket(juce::Graphics& g, float cx, float cy, bool active, bool pwr, const juce::String& label)
    {
        g.setFont(LunaticCompat::makeFont(8.2f, true));
        g.setColour(active ? (pwr ? juce::Colour(0xffe0f2fe) : juce::Colour(0xff94a3b8))
                           : juce::Colour(0xff64748b));
        g.drawText(label, static_cast<int>(cx - 24), static_cast<int>(cy - 28), 48, 12, juce::Justification::centred);

        LunaticUI::drawSkyLed(g, cx + 22.0f, cy, 2.2f, pwr && active);
        LunaticUI::drawChromeJackSocket(g, cx, cy);
    }

    bool fetSelected = false;
    float animPos    = 1.0f;
    float targetPos  = 1.0f;
    float liftAmt    = 0.0f;

    std::function<bool()> isPowerOn;
    std::function<void(bool)> onFetChanged;
    juce::ParameterAttachment attachment;
};

class LunarToggleSwitch : public juce::Component
{
public:
    enum class Emblem { Shine, Apollo };

    LunarToggleSwitch(juce::RangedAudioParameter& param,
                      juce::String labelText,
                      Emblem emblemType,
                      std::function<bool()> isPowerOnFn)
        : label(std::move(labelText)),
          emblem(emblemType),
          isPowerOn(std::move(isPowerOnFn)),
          attachment(param, [this](float v) { stateOn = (v > 0.5f); repaint(); }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
    }

    void paint(juce::Graphics& g) override
    {
        const float cx = static_cast<float>(getWidth()) * 0.5f;
        const bool pwr = isPowerOn ? isPowerOn() : true;
        const bool lit = pwr && stateOn;

        g.setFont(LunaticCompat::makeFont(7.8f, true));
        g.setColour(juce::Colour(0xffcbd5e1));
        g.drawText(label, 0, 2, getWidth(), 14, juce::Justification::centred);

        LunaticUI::drawSkyLed(g, cx, 23.0f, 2.1f, lit);
        LunaticUI::drawChromeBatLever(g, cx, 52.0f, stateOn ? -1 : 1);

        const float iy = 112.0f;
        g.setColour(lit ? juce::Colour(LunaticUI::kSkyBright) : juce::Colour(0xff5a6475));

        if (emblem == Emblem::Shine)
        {
            g.drawEllipse(cx - 4.0f, iy - 4.0f, 8.0f, 8.0f, 1.15f);
            g.fillEllipse(cx - 1.5f, iy - 1.5f, 3.0f, 3.0f);
            for (int deg : { 0, 90, 180, 270 })
            {
                const float rad = juce::degreesToRadians(static_cast<float>(deg));
                g.drawLine(cx + std::cos(rad) * 5.8f, iy + std::sin(rad) * 5.8f,
                           cx + std::cos(rad) * 8.4f, iy + std::sin(rad) * 8.4f, 1.1f);
            }
        }
        else
        {
            g.drawEllipse(cx - 5.0f, iy - 5.0f, 10.0f, 10.0f, 1.15f);
            g.drawEllipse(cx - 2.7f, iy - 2.3f, 2.2f, 2.2f, 0.8f);
            g.fillEllipse(cx + 1.0f, iy + 0.8f, 1.7f, 1.7f);

            juce::Path orbit;
            orbit.addEllipse(-9.0f, -3.0f, 18.0f, 6.0f);
            orbit.applyTransform(juce::AffineTransform::rotation(-0.42f).translated(cx, iy));
            g.strokePath(orbit, juce::PathStrokeType(0.95f));
        }
    }

    void mouseDown(const juce::MouseEvent&) override
    {
        attachment.setValueAsCompleteGesture(stateOn ? 0.0f : 1.0f);
    }

private:
    juce::String label;
    Emblem emblem;
    bool stateOn = false;
    std::function<bool()> isPowerOn;
    juce::ParameterAttachment attachment;
};

class LunarPhaseThreeWaySwitch : public juce::Component
{
public:
    LunarPhaseThreeWaySwitch(juce::RangedAudioParameter& param,
                             std::function<bool()> isPowerOnFn)
        : isPowerOn(std::move(isPowerOnFn)),
          attachment(param, [this](float v) { currentPos = juce::jlimit(0, 2, static_cast<int>(std::round(v))); repaint(); }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
    }

    void paint(juce::Graphics& g) override
    {
        const float cx = static_cast<float>(getWidth()) * 0.5f - 2.0f;
        const float cy = 52.0f;
        const bool pwr = isPowerOn ? isPowerOn() : true;

        const auto hi    = pwr ? juce::Colour(0xffe2e8f0) : juce::Colour(0xff64748b);
        const auto skyHi = pwr ? juce::Colour(LunaticUI::kSkyBright) : juce::Colour(0xff64748b);
        const auto ambHi = pwr ? juce::Colour(LunaticUI::kAmberHi)   : juce::Colour(0xff64748b);
        const auto lo    = juce::Colour(0xff525b6a);

        g.setFont(LunaticCompat::makeFont(7.4f, true));
        g.setColour(currentPos == 0 ? hi : lo);
        g.drawText("FULL", static_cast<int>(cx - 18), 8, 36, 12, juce::Justification::centred);

        g.setFont(LunaticCompat::makeFont(6.8f, true));
        g.setColour(currentPos == 1 ? ambHi : lo);
        g.drawText("HALF", static_cast<int>(cx + 10), static_cast<int>(cy - 6), 24, 12, juce::Justification::centredLeft);

        g.setColour(currentPos == 2 ? hi : lo);
        g.drawText("CRESCENT", static_cast<int>(cx - 24), 80, 48, 12, juce::Justification::centred);

        const int leverPos = (currentPos == 0) ? -1 : (currentPos == 2 ? 1 : 0);
        LunaticUI::drawChromeBatLever(g, cx, cy, leverPos);

        const float py = 112.0f;
        const float r  = 4.2f;

        g.setColour(currentPos == 0 ? skyHi : juce::Colour(0xff495261));
        g.fillEllipse(cx - 13.0f - r, py - r, r * 2.0f, r * 2.0f);

        g.setColour(currentPos == 1 ? ambHi : juce::Colour(0xff495261));
        g.drawEllipse(cx - r, py - r, r * 2.0f, r * 2.0f, 1.0f);
        juce::Path half;
        half.addPieSegment(cx - r, py - r, r * 2.0f, r * 2.0f, juce::MathConstants<float>::pi, juce::MathConstants<float>::twoPi, 0.0f);
        g.fillPath(half);

        g.setColour(currentPos == 2 ? skyHi : juce::Colour(0xff495261));
        const float cxC = cx + 13.0f;
        juce::Path cres;
        cres.addCentredArc(cxC, py, r, r, 0.0f, 0.45f, juce::MathConstants<float>::twoPi - 0.45f, true);
        cres.addCentredArc(cxC + 2.2f, py, r * 0.78f, r * 0.78f, 0.0f, juce::MathConstants<float>::twoPi - 0.55f, 0.55f, false);
        cres.closeSubPath();
        g.fillPath(cres);
    }

    void mouseDown(const juce::MouseEvent& e) override
    {
        if (e.y >= 98)
        {
            const float cx = static_cast<float>(getWidth()) * 0.5f - 2.0f;
            int nextPos = 1;
            if (e.x < cx - 6.0f)      nextPos = 0;
            else if (e.x > cx + 6.0f) nextPos = 2;
            attachment.setValueAsCompleteGesture(static_cast<float>(nextPos));
            return;
        }

        int nextPos = 1;
        if (e.y < 38)      nextPos = 0;
        else if (e.y > 66) nextPos = 2;
        else               nextPos = (currentPos == 1) ? 0 : 1;
        attachment.setValueAsCompleteGesture(static_cast<float>(nextPos));
    }

private:
    int currentPos = 0;
    std::function<bool()> isPowerOn;
    juce::ParameterAttachment attachment;
};

class SkyBluePowerRocker : public juce::Component
{
public:
    SkyBluePowerRocker(juce::RangedAudioParameter& param,
                       std::function<void()> onChangedFn,
                       std::function<bool()> isFaultFn = nullptr)
        : onChanged(std::move(onChangedFn)),
          isFault(std::move(isFaultFn)),
          attachment(param, [this](float v)
                     {
                         powerOn = (v > 0.5f);
                         repaint();
                         if (onChanged) onChanged();
                     }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
    }

    void paint(juce::Graphics& g) override
    {
        const float cx = static_cast<float>(getWidth()) * 0.5f;
        const bool fault = isFault && isFault();
        LunaticUI::drawSkyLed(g, cx, 14.0f, 3.6f, powerOn, fault ? 0xffef4444u : LunaticUI::kSkyBright);

        g.setColour(juce::Colour(0xff08090c));
        g.fillRoundedRectangle(cx - 15.0f, 34.0f, 30.0f, 48.0f, 3.0f);
        g.setColour(juce::Colour(0xff3a414d));
        g.drawRoundedRectangle(cx - 15.0f, 34.0f, 30.0f, 48.0f, 3.0f, 1.0f);

        if (powerOn)
        {
            juce::ColourGradient glow(juce::Colour(LunaticUI::kSkyCore).withAlpha(0.32f), cx, 58.0f,
                                      juce::Colour(LunaticUI::kSkyCore).withAlpha(0.0f), cx + 26.0f, 84.0f, true);
            g.setGradientFill(glow);
            g.fillRoundedRectangle(cx - 22.0f, 28.0f, 44.0f, 60.0f, 8.0f);

            juce::ColourGradient onGrad(juce::Colour(0xffe0f2fe), cx, 38.0f,
                                        juce::Colour(0xff0284c7), cx, 78.0f, false);
            g.setGradientFill(onGrad);
        }
        else
        {
            juce::ColourGradient offGrad(juce::Colour(0xff0e1f2b), cx, 38.0f,
                                         juce::Colour(0xff1a3a4f), cx, 78.0f, false);
            g.setGradientFill(offGrad);
        }
        g.fillRoundedRectangle(cx - 11.5f, 38.0f, 23.0f, 40.0f, 2.0f);

        // Crisp high-contrast I (ON) / O (OFF) rocker symbols
        g.setColour(powerOn ? juce::Colours::white : juce::Colour(0xff64748b));
        g.drawLine(cx, 43.0f, cx, 50.5f, 1.9f);
        g.setColour(powerOn ? juce::Colour(0xff082f49) : juce::Colour(0xffcbd5e1));
        g.drawEllipse(cx - 3.4f, 65.5f, 6.8f, 6.8f, 1.55f);
    }

    void mouseDown(const juce::MouseEvent&) override
    {
        attachment.setValueAsCompleteGesture(powerOn ? 0.0f : 1.0f);
    }

    bool isOn() const noexcept { return powerOn; }

private:
    bool powerOn = true;
    std::function<void()> onChanged;
    std::function<bool()> isFault;
    juce::ParameterAttachment attachment;
};

class LunalatorPowerModeSwitch : public juce::Component
{
public:
    LunalatorPowerModeSwitch(juce::RangedAudioParameter& param,
                             std::function<bool()> isPowerOnFn,
                             std::function<void()> onModeChangedFn = nullptr)
        : isPowerOn(std::move(isPowerOnFn)),
          onModeChanged(std::move(onModeChangedFn)),
          attachment(param, [this](float v)
                     {
                         currentMode = juce::jlimit(0, 2, static_cast<int>(std::round(v)));
                         repaint();
                         if (onModeChanged) onModeChanged();
                     }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
    }

    void paint(juce::Graphics& g) override
    {
        const bool pwr   = isPowerOn ? isPowerOn() : true;
        const float swCx = static_cast<float>(getWidth()) * 0.5f - 14.0f;
        const float swCy = 36.0f;

        // Color-coded mode LED: Sky-Blue (150W UL) / Warm Amber (150W PENT) / Vintage Emerald (100W 6L6)
        constexpr uint32_t kEmeraldHi = 0xff34d399;
        const uint32_t ledCol = (currentMode == 0) ? LunaticUI::kSkyBright
                              : (currentMode == 1) ? LunaticUI::kAmberHi
                                                   : kEmeraldHi;
        LunaticUI::drawSkyLed(g, swCx, 9.0f, 2.3f, pwr, ledCol);

        const int leverPos = (currentMode == 0) ? -1 : (currentMode == 1 ? 0 : 1);
        LunaticUI::drawChromeBatLever(g, swCx, swCy, leverPos);

        // Clean 3-position side legend aligned with Top / Mid / Bottom bat positions
        const int lblX = static_cast<int>(swCx + 13.0f);
        const int lblW = getWidth() - lblX;
        const auto dim = juce::Colour(0xff525b6a);
        g.setFont(LunaticCompat::makeFont(6.8f, true));

        g.setColour((currentMode == 0 && pwr) ? juce::Colour(LunaticUI::kSkyBright) : dim);
        g.drawText("UL",   lblX, 16, lblW, 11, juce::Justification::centredLeft);

        g.setColour((currentMode == 1 && pwr) ? juce::Colour(LunaticUI::kAmberHi) : dim);
        g.drawText("PENT", lblX, 31, lblW, 11, juce::Justification::centredLeft);

        g.setColour((currentMode == 2 && pwr) ? juce::Colour(kEmeraldHi) : dim);
        g.drawText("6L6",  lblX, 46, lblW, 11, juce::Justification::centredLeft);

        // Active mode readout footer
        const char* modeText = (currentMode == 0) ? "150W UL"
                             : (currentMode == 1) ? "150W PENT"
                                                  : "100W 6L6";
        g.setFont(LunaticCompat::makeFont(7.2f, true));
        g.setColour(pwr ? juce::Colour(ledCol) : juce::Colour(0xff64748b));
        g.drawText(modeText, 0, 62, getWidth(), 12, juce::Justification::centred);
    }

    void mouseDown(const juce::MouseEvent& e) override
    {
        int nextMode = currentMode;
        if (e.y >= 58)
            nextMode = (currentMode + 1) % 3;
        else if (e.y < 27)
            nextMode = 0;
        else if (e.y < 44)
            nextMode = 1;
        else
            nextMode = 2;

        if (nextMode == currentMode)
            nextMode = (currentMode + 1) % 3;

        attachment.setValueAsCompleteGesture(static_cast<float>(nextMode));
    }

private:
    int currentMode = 0;
    std::function<bool()> isPowerOn;
    std::function<void()> onModeChanged;
    juce::ParameterAttachment attachment;
};

class LunalatorCabSwitch : public juce::Component
{
public:
    LunalatorCabSwitch(juce::RangedAudioParameter& param, std::function<bool()> isPowerOnFn)
        : isPowerOn(std::move(isPowerOnFn)),
          attachment(param, [this](float v) { cabOn = (v > 0.5f); repaint(); }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
    }

    void paint(juce::Graphics& g) override
    {
        const bool pwr    = isPowerOn ? isPowerOn() : true;
        const bool active = pwr && cabOn;

        const float swCx = static_cast<float>(getWidth()) * 0.5f;
        const float swCy = 36.0f;

        LunaticUI::drawSkyLed(g, swCx, 9.0f, 2.3f, active);
        LunaticUI::drawChromeBatLever(g, swCx, swCy, cabOn ? -1 : 1);

        g.setFont(LunaticCompat::makeFont(7.6f, true));
        g.setColour(active ? juce::Colour(LunaticUI::kSkyBright) : juce::Colour(0xff64748b));
        g.drawText(cabOn ? "ON" : "BYPASS", 0, 62, getWidth(), 12, juce::Justification::centred);
    }

    void mouseDown(const juce::MouseEvent&) override
    {
        attachment.setValueAsCompleteGesture(cabOn ? 0.0f : 1.0f);
    }

private:
    bool cabOn = true;
    std::function<bool()> isPowerOn;
    juce::ParameterAttachment attachment;
};

// =============================================================================
// 5. MAIN 3U STUDIO RACK EDITOR (1160 x 396)
// =============================================================================
class LunaticToneMachineAudioProcessorEditor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit LunaticToneMachineAudioProcessorEditor(LunaticToneMachineAudioProcessor& p)
        : AudioProcessorEditor(&p), processor(p)
    {
        setLookAndFeel(&lnf);

        auto isPowerOnFn = [this]()
        {
            return (powerRocker ? powerRocker->isOn() : true) && !processor.isCircuitTampered();
        };

        if (auto* pwrParam = processor.apvts.getParameter("powerOn"))
        {
            powerRocker = std::make_unique<SkyBluePowerRocker>(
                *pwrParam,
                [this]() { refreshPowerDependentUI(); },
                [this]() { return processor.isCircuitTampered(); });
            addAndMakeVisible(*powerRocker);
        }

        const std::array<std::tuple<const char*, const char*, bool>, 11> specs {{
            { "fetGain",    "FET GAIN", false },
            { "volume",     "VOLUME",   false },
            { "treble",     "TREBLE",   false },
            { "middle",     "MIDDLE",   false },
            { "bass",       "BASS",     false },
            { "highFilter", "HIGH",     true  },
            { "lowFilter",  "LOW",      true  },
            { "revSend",    "SEND",     false },
            { "revReturn",  "RETURN",   false },
            { "master",     "MASTER",   false },
            { "presence",   "PRESENCE", false }
        }};

        for (size_t i = 0; i < ampKnobs.size(); ++i)
        {
            auto [id, name, stepped] = specs[i];
            setupKnob(ampKnobs[i], id, name, stepped, false);
        }

        // 1U Lunalator Knobs
        setupKnob(inputTrimKnob, "inputTrim", "LEVEL (dB)", false, true);
        setupKnob(outVolKnob,    "outVol",    "OUT VOL",    false, true);

        if (auto* shineParam = processor.apvts.getParameter("shine"))
        {
            shineSwitch = std::make_unique<LunarToggleSwitch>(*shineParam, "SHINE", LunarToggleSwitch::Emblem::Shine, isPowerOnFn);
            addAndMakeVisible(*shineSwitch);
        }
        if (auto* apolloParam = processor.apvts.getParameter("apollo"))
        {
            apolloSwitch = std::make_unique<LunarToggleSwitch>(*apolloParam, "APOLLO", LunarToggleSwitch::Emblem::Apollo, isPowerOnFn);
            addAndMakeVisible(*apolloSwitch);
        }
        if (auto* modeParam = processor.apvts.getParameter("mode"))
        {
            phaseSwitch = std::make_unique<LunarPhaseThreeWaySwitch>(*modeParam, isPowerOnFn);
            addAndMakeVisible(*phaseSwitch);
        }
        if (auto* pwrModeParam = processor.apvts.getParameter("pwrMode"))
        {
            pwrModeSwitch = std::make_unique<LunalatorPowerModeSwitch>(
                *pwrModeParam, isPowerOnFn, [this]() { repaint(); });
            addAndMakeVisible(*pwrModeSwitch);
        }
        if (auto* cabParam = processor.apvts.getParameter("cabOn"))
        {
            cabSwitch = std::make_unique<LunalatorCabSwitch>(*cabParam, isPowerOnFn);
            addAndMakeVisible(*cabSwitch);
        }

        // Added LAST so the right-angle pancake plug drapes cleanly above the 1U rack
        if (auto* fetParam = processor.apvts.getParameter("fetOn"))
        {
            inputJacks = std::make_unique<RightAngleInputJackSelector>(
                *fetParam, isPowerOnFn,
                [this](bool fetOn)
                {
                    fetActiveState = fetOn;
                    updateControlAlphas();
                });
            addAndMakeVisible(*inputJacks);
        }

        const bool tamperedInit = processor.isCircuitTampered();
        goopIntegrity = tamperedInit ? 0.0f : 1.0f;
        tubeWarmth    = isPowerOnFn() ? 1.0f : 0.0f;
        updateControlAlphas();

        // Called AFTER all child components are created so resized() lays out every control
        setOpaque(true);
        setSize(1160, 396);
    }

    ~LunaticToneMachineAudioProcessorEditor() override
    {
        stopTimer();
        setLookAndFeel(nullptr);
    }

    void paint(juce::Graphics& g) override
    {
        if (cachedBackground.isValid())
        {
            g.drawImage(cachedBackground,
                        getLocalBounds().toFloat(),
                        juce::RectanglePlacement::stretchToFit);
        }
        else
        {
            g.fillAll(juce::Colour(0xff08090c));
        }

        const int  curPwrMode = processor.getPowerMode();
        const bool tampered   = processor.isCircuitTampered();

        // 2U Dynamic Power Mode & Tamper Status Text
        g.setColour(juce::Colour(0xff64748b));
        g.setFont(LunaticCompat::makeFont(7.0f, true));
        g.drawText(curPwrMode == 2 ? "100W 6L6 MODULE" : (curPwrMode == 1 ? "150W PENT MODULE" : "150W UL MODULE"),
                   994, 96, 100, 12, juce::Justification::centred);

        g.drawText(curPwrMode == 2 ? juce::String::fromUTF8("100W TUBE PREAMP  \xc2\xb7  DIRECT LTP PI  \xc2\xb7  6L6GC POWER")
                           : (curPwrMode == 1 ? juce::String::fromUTF8("150W TUBE PREAMP  \xc2\xb7  12BH7 CF DRIVER  \xc2\xb7  6550A PENTODE")
                                              : juce::String::fromUTF8("150W TUBE PREAMP  \xc2\xb7  12BH7 CF DRIVER  \xc2\xb7  6550A UL POWER")),
                   68, 234, 460, 12, juce::Justification::centredLeft);

        if (tampered)
        {
            g.setColour(juce::Colour(0xffef4444));
            g.drawText(juce::String::fromUTF8("WARRANTY VOID  \xc2\xb7  CHECK CHASSIS"), 870, 234, 222, 12, juce::Justification::centredRight);
        }
        else
        {
            g.drawText(curPwrMode == 2 ? juce::String::fromUTF8("SERIES 100  \xc2\xb7  MK VII")
                           : juce::String::fromUTF8("SERIES 150  \xc2\xb7  MK VII"),
                       940, 234, 152, 12, juce::Justification::centredRight);
        }

        // Hidden Easter Egg: 2U X-Ray Chassis Cutaway
        if (xrayAlpha > 0.002f)
        {
            const bool pwr = powerRocker ? powerRocker->isOn() : true;
            LunaticUI::drawXRayChassisInterior(g, xrayAlpha, tubeWarmth, glowPre, glowPwr, animPhase, pwr,
                                               tampered, goopNoticeFrames > 0, goopIntegrity, goopSparkFlash, curPwrMode);
        }

        // 1U Dynamic Status LED & Label
        const float bCx = 958.0f;
        const bool  pwr = powerRocker ? powerRocker->isOn() : true;
        LunaticUI::drawSkyLed(g, bCx - 22.0f, 360.0f, 2.3f, pwr, tampered ? 0xffef4444u : LunaticUI::kSkyBright);
        g.setColour(tampered ? juce::Colour(0xffef4444) : juce::Colour(0xff9aa5b6));
        g.setFont(LunaticCompat::makeFont(7.5f, true));
        g.drawText(tampered ? "FAULT" : "ACTIVE", static_cast<int>(bCx - 12), 354, 48, 12, juce::Justification::centredLeft);
    }

    void paintOverChildren(juce::Graphics& g) override
    {
        if (xrayAlpha > 0.02f)
        {
            // Subtle sky-blue highlight on the 4 2U hex screws + clean CLOSE LID badge
            g.setColour(juce::Colour(LunaticUI::kSkyBright).withAlpha(0.55f * xrayAlpha));
            for (const auto& pt : getCornerScrews2U())
                g.drawEllipse(pt.x - 6.0f, pt.y - 6.0f, 12.0f, 12.0f, 1.0f);

            const auto badge = getCloseBadgeBounds();
            g.setColour(juce::Colour(0xff0b0f16).withAlpha(0.88f * xrayAlpha));
            g.fillRoundedRectangle(badge, 3.0f);
            g.setColour(juce::Colour(LunaticUI::kSkyCore).withAlpha(0.75f * xrayAlpha));
            g.drawRoundedRectangle(badge, 3.0f, 0.9f);
            g.setColour(juce::Colour(LunaticUI::kSkyBright).withAlpha(0.95f * xrayAlpha));
            g.setFont(LunaticCompat::makeFont(7.2f, true));
            g.drawText("CLOSE LID", badge.toNearestInt(), juce::Justification::centred);
        }
    }

    void mouseDown(const juce::MouseEvent& e) override
    {
        const auto pos = e.position;
        if (isNearCornerScrew2U(pos) || (xrayOpen && getCloseBadgeBounds().contains(pos)))
        {
            xrayOpen = !xrayOpen;
            if (!xrayOpen)
                goopNoticeFrames = 0;
            updateControlAlphas();
            if (!isTimerRunning())
                startTimerHz(30);
            repaint();
        }
        else if (xrayOpen && getGoopBounds().contains(pos))
        {
            const bool nextBroken = !processor.isCircuitTampered();
            processor.setCircuitTampered(nextBroken);
            if (nextBroken)
            {
                // Instant 1-click goop shatter -> electrical spark + complete circuit mute!
                goopIntegrity    = 0.0f;
                goopSparkFlash   = 1.0f;
                goopNoticeFrames = 0;
            }
            else
            {
                // Re-goop & restore circuit (epoxy smoothly pours back + 2.5s cheeky plaque note)
                goopSparkFlash   = 0.0f;
                goopNoticeFrames = 75;
            }
            refreshPowerDependentUI();
            if (!isTimerRunning())
                startTimerHz(30);
        }
    }

    void mouseMove(const juce::MouseEvent& e) override
    {
        const auto pos = e.position;
        const bool hot = isNearCornerScrew2U(pos)
                      || (xrayOpen && (getCloseBadgeBounds().contains(pos) || getGoopBounds().contains(pos)));
        setMouseCursor(hot ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
    }

    void resized() override
    {
        if (inputJacks)
            inputJacks->setBounds(0, 50, 134, 346);

        const std::array<int, 11> knobX { 166, 226, 414, 477, 540, 608, 672, 744, 808, 882, 946 };
        for (size_t i = 0; i < ampKnobs.size(); ++i)
        {
            const int cx = knobX[i];
            ampKnobs[i].slider.setBounds(cx - 28, 132 - 28, 56, 56);
            ampKnobs[i].label.setBounds(cx - 32, 176, 64, 16);
        }

        if (shineSwitch)  shineSwitch->setBounds(262, 82, 36, 126);
        if (apolloSwitch) apolloSwitch->setBounds(298, 82, 36, 126);
        if (phaseSwitch)  phaseSwitch->setBounds(332, 82, 52, 126);

        if (powerRocker)
            powerRocker->setBounds(1018, 112, 52, 92);

        // 1U Lunalator Controls (6-Bay Balanced Layout)
        inputTrimKnob.slider.setBounds(314 - 48, 331 - 34, 96, 68);
        inputTrimKnob.label.setBounds(314 - 40, 360, 80, 14);

        if (pwrModeSwitch)
            pwrModeSwitch->setBounds(456 - 46, 298, 92, 76);

        if (cabSwitch)
            cabSwitch->setBounds(580 - 36, 298, 72, 76);

        outVolKnob.slider.setBounds(722 - 48, 331 - 34, 96, 68);
        outVolKnob.label.setBounds(722 - 40, 360, 80, 14);
        rebuildStaticBackground();
    }

private:
    struct KnobUnit
    {
        juce::Slider slider;
        juce::Label label;
        std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment;
    };

    void setupKnob(KnobUnit& unit, const juce::String& paramId,
                   const juce::String& name, bool stepped, bool isDb)
    {
        unit.slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        unit.slider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        unit.slider.setPopupDisplayEnabled(true, true, this);
        unit.slider.setNumDecimalPlacesToDisplay(stepped ? 0 : 1);
        if (isDb) unit.slider.setTextValueSuffix(" dB");
        unit.slider.setMouseCursor(juce::MouseCursor::UpDownResizeCursor);
        unit.slider.getProperties().set("stepped", stepped);
        unit.slider.getProperties().set("isDb", isDb);
        unit.slider.getProperties().set("compact", isDb);
        addAndMakeVisible(unit.slider);

        unit.label.setText(name, juce::dontSendNotification);
        unit.label.setJustificationType(juce::Justification::centred);
        unit.label.setColour(juce::Label::textColourId, juce::Colour(0xffd5dde8));
        unit.label.setFont(LunaticCompat::makeFont(isDb ? 8.0f : 8.8f, true));
        unit.label.setInterceptsMouseClicks(false, false);
        addAndMakeVisible(unit.label);

        unit.attachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
            processor.apvts, paramId, unit.slider);

        if (auto* param = processor.apvts.getParameter(paramId))
        {
            const double defVal = static_cast<double>(param->convertFrom0to1(param->getDefaultValue()));
            unit.slider.setDoubleClickReturnValue(true, defVal);
        }
    }

    static std::array<juce::Point<float>, 4> getCornerScrews2U() noexcept
    {
        return {{
            { 56.0f,   15.0f  },
            { 1104.0f, 15.0f  },
            { 56.0f,   245.0f },
            { 1104.0f, 245.0f }
        }};
    }

    static juce::Rectangle<float> getCloseBadgeBounds() noexcept
    {
        return { 1014.0f, 9.0f, 76.0f, 16.0f };
    }

    static juce::Rectangle<float> getGoopBounds() noexcept
    {
        // Covers the hand-poured black epoxy puddle on the center turret board
        return { 454.0f, 127.0f, 148.0f, 88.0f };
    }

    static bool isNearCornerScrew2U(juce::Point<float> p) noexcept
    {
        for (const auto& sc : getCornerScrews2U())
            if (sc.getDistanceFrom(p) <= 13.0f)
                return true;
        return false;
    }

    void updateControlAlphas()
    {
        const float ghost = 1.0f - 0.84f * xrayAlpha;
        const bool  allow2UInput = !xrayOpen;
        for (size_t i = 0; i < ampKnobs.size(); ++i)
        {
            const float baseA = (i == 0 && !fetActiveState) ? 0.42f : 1.0f;
            ampKnobs[i].slider.setAlpha(baseA * ghost);
            ampKnobs[i].label.setAlpha(baseA * ghost);
            ampKnobs[i].slider.setInterceptsMouseClicks(allow2UInput, allow2UInput);
            ampKnobs[i].label.setInterceptsMouseClicks(false, false);
        }
        if (shineSwitch)
        {
            shineSwitch->setAlpha(ghost);
            shineSwitch->setInterceptsMouseClicks(allow2UInput, allow2UInput);
        }
        if (apolloSwitch)
        {
            apolloSwitch->setAlpha(ghost);
            apolloSwitch->setInterceptsMouseClicks(allow2UInput, allow2UInput);
        }
        if (phaseSwitch)
        {
            phaseSwitch->setAlpha(ghost);
            phaseSwitch->setInterceptsMouseClicks(allow2UInput, allow2UInput);
        }
        if (inputJacks)
        {
            inputJacks->setAlpha(1.0f - 0.72f * xrayAlpha);
            inputJacks->setInterceptsMouseClicks(allow2UInput, allow2UInput);
        }
        // Keep Power Rocker readable & interactive in X-Ray mode so users can watch tubes warm up / cool down
        if (powerRocker)
            powerRocker->setAlpha(1.0f - 0.35f * xrayAlpha);
    }

    void timerCallback() override
    {
        const float target = xrayOpen ? 1.0f : 0.0f;
        xrayAlpha += (target - xrayAlpha) * 0.22f;
        if (std::fabs(target - xrayAlpha) < 0.005f)
            xrayAlpha = target;

        const bool tampered   = processor.isCircuitTampered();
        const bool pwr        = (powerRocker ? powerRocker->isOn() : true) && !tampered;
        const float warmTarget = pwr ? 1.0f : 0.0f;
        tubeWarmth += (warmTarget - tubeWarmth) * (pwr ? 0.08f : 0.14f);

        const float goopTarget = tampered ? 0.0f : 1.0f;
        goopIntegrity += (goopTarget - goopIntegrity) * (tampered ? 0.35f : 0.16f);
        if (std::fabs(goopTarget - goopIntegrity) < 0.005f)
            goopIntegrity = goopTarget;

        if (goopSparkFlash > 0.005f)
            goopSparkFlash *= 0.78f;
        else
            goopSparkFlash = 0.0f;

        const float rawPre = std::clamp(processor.getPreampMeter() * 0.65f, 0.0f, 1.0f);
        const float rawPwr = std::clamp(processor.getPowerMeter()  * 0.55f, 0.0f, 1.0f);
        glowPre += (rawPre - glowPre) * (rawPre > glowPre ? 0.45f : 0.16f);
        glowPwr += (rawPwr - glowPwr) * (rawPwr > glowPwr ? 0.45f : 0.14f);

        if (goopNoticeFrames > 0)
            --goopNoticeFrames;

        animPhase += 0.11f;
        if (animPhase > juce::MathConstants<float>::twoPi * 100.0f)
            animPhase = 0.0f;

        updateControlAlphas();
        repaint(0, 0, getWidth(), 262);

        if (!xrayOpen && xrayAlpha <= 0.001f)
        {
            xrayAlpha = 0.0f;
            updateControlAlphas();
            stopTimer();
            repaint();
        }
    }

    void refreshPowerDependentUI()
    {
        if (xrayOpen && !isTimerRunning())
            startTimerHz(30);
        if (powerRocker)   powerRocker->repaint();
        if (inputJacks)    inputJacks->repaint();
        if (shineSwitch)   shineSwitch->repaint();
        if (apolloSwitch)  apolloSwitch->repaint();
        if (phaseSwitch)   phaseSwitch->repaint();
        if (pwrModeSwitch) pwrModeSwitch->repaint();
        if (cabSwitch)     cabSwitch->repaint();
        repaint();
    }

    LunaticToneMachineAudioProcessor& processor;
    LunaticRackLookAndFeel lnf;

    std::array<KnobUnit, 11> ampKnobs;
    KnobUnit inputTrimKnob;
    KnobUnit outVolKnob;

    std::unique_ptr<RightAngleInputJackSelector> inputJacks;
    std::unique_ptr<LunarToggleSwitch>           shineSwitch;
    std::unique_ptr<LunarToggleSwitch>           apolloSwitch;
    std::unique_ptr<LunarPhaseThreeWaySwitch>    phaseSwitch;
    std::unique_ptr<SkyBluePowerRocker>          powerRocker;
    std::unique_ptr<LunalatorPowerModeSwitch>    pwrModeSwitch;
    std::unique_ptr<LunalatorCabSwitch>          cabSwitch;

    bool  fetActiveState = false;
    bool  xrayOpen       = false;
    float xrayAlpha      = 0.0f;
    float tubeWarmth     = 1.0f;
    float glowPre        = 0.0f;
    float glowPwr        = 0.0f;
    float animPhase        = 0.0f;
    float goopIntegrity    = 1.0f;
    float goopSparkFlash   = 0.0f;
    int   goopNoticeFrames = 0;
    void rebuildStaticBackground()
    {
        const int width  = getWidth();
        const int height = getHeight();
        if (width <= 0 || height <= 0)
            return;

        constexpr float kHiDpiScale = 2.0f;
        cachedBackground = juce::Image(juce::Image::RGB,
                                       static_cast<int>(width * kHiDpiScale),
                                       static_cast<int>(height * kHiDpiScale),
                                       true);
        juce::Graphics g(cachedBackground);
        g.addTransform(juce::AffineTransform::scale(kHiDpiScale));

        g.fillAll(juce::Colour(0xff08090c));

        auto drawRackChassis = [&g](float ry, float rh, float slotTop, float slotBot)
        {
            juce::ColourGradient earGrad(juce::Colour(0xff14171c), 0.0f, ry,
                                         juce::Colour(0xff1e222a), 48.0f, ry, false);
            g.setGradientFill(earGrad);
            g.fillRoundedRectangle(0.0f, ry, 48.0f, rh, 3.0f);
            g.fillRoundedRectangle(1112.0f, ry, 48.0f, rh, 3.0f);

            for (float sx : { 12.0f, 1126.0f })
            {
                for (float sy : { slotTop, slotBot })
                {
                    g.setColour(juce::Colour(0xff060709));
                    g.fillRoundedRectangle(sx, sy, 22.0f, 12.0f, 6.0f);
                    g.setColour(juce::Colour(0xff363c46));
                    g.drawRoundedRectangle(sx, sy, 22.0f, 12.0f, 6.0f, 1.0f);
                    LunaticUI::drawRackBolt(g, sx + 11.0f, sy + 6.0f);
                }
            }

            juce::ColourGradient panelGrad(juce::Colour(0xff22262e), 46.0f, ry,
                                           juce::Colour(0xff101217), 46.0f, ry + rh, false);
            g.setGradientFill(panelGrad);
            g.fillRoundedRectangle(46.0f, ry, 1068.0f, rh, 2.5f);
            g.setColour(juce::Colour(0xff343943));
            g.drawRoundedRectangle(46.5f, ry + 0.5f, 1067.0f, rh - 1.0f, 2.0f, 1.0f);

            g.setColour(juce::Colours::white.withAlpha(0.12f));
            g.drawLine(47.0f, ry + 1.2f, 1113.0f, ry + 1.2f, 1.0f);

            LunaticUI::drawPanelHexScrew(g, 56.0f, ry + 11.0f);
            LunaticUI::drawPanelHexScrew(g, 1104.0f, ry + 11.0f);
            LunaticUI::drawPanelHexScrew(g, 56.0f, ry + rh - 11.0f);
            LunaticUI::drawPanelHexScrew(g, 1104.0f, ry + rh - 11.0f);
        };

        // 1. Static 2U Top Rack (Lunatic Tone Machine)
        drawRackChassis(4.0f, 252.0f, 42.0f, 206.0f);

        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.22f));
        g.drawLine(60.0f, 42.0f, 1100.0f, 42.0f, 0.9f);
        g.drawLine(60.0f, 226.0f, 1100.0f, 226.0f, 0.9f);

        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.16f));
        for (float x : { 134.0f, 258.0f, 382.0f, 572.0f, 708.0f, 844.0f, 984.0f })
            g.drawLine(x, 50.0f, x, 218.0f, 0.9f);

        g.setColour(juce::Colour(0xff9aa5b6));
        g.setFont(LunaticCompat::makeFont(8.5f, true));
        const std::array<std::pair<const char*, int>, 8> headers2U {{
            { "INPUT", 97 }, { "PREAMP", 196 }, { "VOICING", 320 }, { "EQ", 477 },
            { "FILTER", 640 }, { "REVERB", 776 }, { "OUTPUT", 914 }, { "POWER", 1044 }
        }};
        for (auto [txt, cx] : headers2U)
            g.drawText(txt, cx - 44, 24, 88, 14, juce::Justification::centred);

        g.setColour(juce::Colour(0xffe2e8f0));
        g.setFont(LunaticCompat::makeFont(12.5f, true));
        g.drawText("LUNATIC", 994, 54, 100, 18, juce::Justification::centred);
        g.setColour(juce::Colour(0xff94a3b8));
        g.setFont(LunaticCompat::makeFont(8.5f, true));
        g.drawText("TONE MACHINE", 994, 72, 100, 14, juce::Justification::centred);
        g.setColour(juce::Colour(LunaticUI::kSkyCore).withAlpha(0.42f));
        g.drawLine(1008.0f, 92.0f, 1080.0f, 92.0f, 0.9f);

        // 2. Static 1U Companion Rack (LUNALATOR)
        drawRackChassis(270.0f, 122.0f, 286.0f, 364.0f);

        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.22f));
        g.drawLine(60.0f, 292.0f, 1100.0f, 292.0f, 0.9f);
        g.drawLine(60.0f, 378.0f, 1100.0f, 378.0f, 0.9f);

        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.16f));
        for (float x : { 234.0f, 394.0f, 518.0f, 642.0f, 802.0f })
            g.drawLine(x, 298.0f, x, 372.0f, 0.9f);

        g.setColour(juce::Colour(0xff9aa5b6));
        g.setFont(LunaticCompat::makeFont(8.5f, true));
        const std::array<std::pair<const char*, int>, 6> headers1U {{
            { "TUBE LOOP", 140 }, { "INPUT TRIM", 314 }, { "PWR MODE", 456 },
            { "CAB SIM", 580 }, { "MASTER OUT", 722 }, { "BUFFER UNIT", 958 }
        }};
        for (auto [txt, cx] : headers1U)
            g.drawText(txt, cx - 62, 276, 124, 12, juce::Justification::centred);

        LunaticUI::drawChromeJackSocket(g, 104.0f, 330.0f);
        LunaticUI::drawChromeJackSocket(g, 176.0f, 330.0f);
        g.setColour(juce::Colour(0xffcfd7e3));
        g.setFont(LunaticCompat::makeFont(8.2f, true));
        g.drawText("SEND",   80,  358, 48, 12, juce::Justification::centred);
        g.drawText("RETURN", 152, 358, 48, 12, juce::Justification::centred);

        const float bCx = 958.0f;
        g.setColour(juce::Colour(LunaticUI::kSkyBright).withAlpha(0.88f));
        juce::Path crescent;
        crescent.addCentredArc(bCx - 54.0f, 322.0f, 6.2f, 6.2f, 0.0f, 0.5f, juce::MathConstants<float>::twoPi - 0.5f, true);
        crescent.addCentredArc(bCx - 51.0f, 322.0f, 4.8f, 4.8f, 0.0f, juce::MathConstants<float>::twoPi - 0.6f, 0.6f, false);
        crescent.closeSubPath();
        g.fillPath(crescent);

        g.setColour(juce::Colour(0xffe2e8f0));
        g.setFont(LunaticCompat::makeFont(14.0f, true));
        g.drawText("LUNALATOR", static_cast<int>(bCx - 42), 313, 98, 18, juce::Justification::centred);
        g.setColour(juce::Colour(0xff7c8798));
        g.setFont(LunaticCompat::makeFont(7.0f, true));
        g.drawText("TUBE BUFFER INTERFACE", static_cast<int>(bCx - 86), 334, 172, 12, juce::Justification::centred);
    }

    juce::Image cachedBackground;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LunaticToneMachineAudioProcessorEditor)
};

juce::AudioProcessorEditor* LunaticToneMachineAudioProcessor::createEditor()
{
    return new LunaticToneMachineAudioProcessorEditor(*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new LunaticToneMachineAudioProcessor();
}
