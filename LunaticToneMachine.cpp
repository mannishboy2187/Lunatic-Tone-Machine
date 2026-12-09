/*
  ==============================================================================
    LunaticToneMachine.cpp — MK III (Ultra Physical Edition)
    Single-File Consolidated JUCE Audio Plugin (VST3 / AU / Standalone)

    Architecture:
      - 2U Top Rack  : LUNATIC TONE MACHINE
                       (8x Oversampling + JFET Boost + Newton-Raphson ZDF 12AX7
                        V1a/V1b + Exact 6-Node MNA 3rd-Order Passive RC Tone Stack
                        + 220k LNFB + 11-Step Filters + 64-Stage Dispersive
                        Physical Spring Reverb + Multi-Node B+1..B+4 Rail +
                        6550A UL Push-Pull + Jiles-Atherton OT Hysteresis &
                        Reactive Speaker GNFB)
      - 1U Companion : LUNALATOR (Series Tube Loop & Level Interface)
                       (Input Trim -12..+12 dB + Dynamic 4x12 Cab Sim
                        + Master Output Volume -24..+12 dB)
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
// 2. DSP ENGINE (ZERO-ALLOCATION, REAL-TIME SAFE — MK II PHYSICAL MODELING)
// =============================================================================
namespace LunaticDSP
{
constexpr double kPi = 3.14159265358979323846;
constexpr float  kInputRefCalibGain = 2.8183829f; // +9.0 dB Hi-Z DI reference calibration (+12.2 dBu = 0 dBFS)

inline float transparentCeiling(float x) noexcept
{
    constexpr float thresh = 0.75f;
    constexpr float limit  = 0.95f;
    const float ax = std::fabs(x);
    if (ax <= thresh)
        return x;

    const float excess = (ax - thresh) / (limit - thresh);
    const float shaped = thresh + (limit - thresh) * std::tanh(excess);
    return std::copysign(shaped, x);
}

// 1st-Order Antiderivative Anti-Aliased tanh (overflow-safe log(cosh(x)))
struct AdaaTanh
{
    double xPrev  = 0.0;
    double f1Prev = 0.0;

    void reset() noexcept
    {
        xPrev  = 0.0;
        f1Prev = 0.0;
    }

    static inline double antideriv(double x) noexcept
    {
        const double ax = std::fabs(x);
        return ax + std::log(1.0 + std::exp(-2.0 * ax)) - 0.6931471805599453;
    }

    inline float process(double x) noexcept
    {
        const double dx = x - xPrev;
        const double f1 = antideriv(x);
        double y = 0.0;
        if (std::fabs(dx) > 1.0e-4)
            y = (f1 - f1Prev) / dx;
        else
            y = std::tanh(0.5 * (x + xPrev));

        xPrev  = x;
        f1Prev = f1;
        return static_cast<float>(y);
    }
};

struct Biquad
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void reset() noexcept { z1 = z2 = 0.0; }

    inline float process(float in) noexcept
    {
        const double x = static_cast<double>(in);
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return static_cast<float>(y);
    }

    void setOnePoleLP(double fs, double fc) noexcept
    {
        fc = std::clamp(fc, 15.0, fs * 0.45);
        const double g = std::exp(-2.0 * kPi * fc / fs);
        b0 = 1.0 - g; b1 = 0.0; b2 = 0.0;
        a1 = -g; a2 = 0.0;
    }

    void setOnePoleHP(double fs, double fc) noexcept
    {
        fc = std::clamp(fc, 10.0, fs * 0.45);
        const double g = std::exp(-2.0 * kPi * fc / fs);
        const double a = 0.5 * (1.0 + g);
        b0 = a; b1 = -a; b2 = 0.0;
        a1 = -g; a2 = 0.0;
    }

    void setLowPass(double fs, double fc, double q) noexcept
    {
        fc = std::clamp(fc, 15.0, fs * 0.45);
        const double w0 = 2.0 * kPi * fc / fs;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * q);
        const double invA0 = 1.0 / (1.0 + alpha);
        b0 = ((1.0 - cw) * 0.5) * invA0;
        b1 = (1.0 - cw) * invA0;
        b2 = b0;
        a1 = (-2.0 * cw) * invA0;
        a2 = (1.0 - alpha) * invA0;
    }

    void setHighPass(double fs, double fc, double q) noexcept
    {
        fc = std::clamp(fc, 10.0, fs * 0.45);
        const double w0 = 2.0 * kPi * fc / fs;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * q);
        const double invA0 = 1.0 / (1.0 + alpha);
        b0 = ((1.0 + cw) * 0.5) * invA0;
        b1 = -(1.0 + cw) * invA0;
        b2 = b0;
        a1 = (-2.0 * cw) * invA0;
        a2 = (1.0 - alpha) * invA0;
    }

    void setPeak(double fs, double fc, double q, double gainDb) noexcept
    {
        fc = std::clamp(fc, 15.0, fs * 0.45);
        gainDb = std::clamp(gainDb, -36.0, 36.0);
        const double A = std::pow(10.0, gainDb / 40.0);
        const double w0 = 2.0 * kPi * fc / fs;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * std::max(0.05, q));
        const double invA0 = 1.0 / (1.0 + alpha / A);
        b0 = (1.0 + alpha * A) * invA0;
        b1 = (-2.0 * cw) * invA0;
        b2 = (1.0 - alpha * A) * invA0;
        a1 = (-2.0 * cw) * invA0;
        a2 = (1.0 - alpha / A) * invA0;
    }

    void setLowShelf(double fs, double fc, double q, double gainDb) noexcept
    {
        fc = std::clamp(fc, 15.0, fs * 0.45);
        const double A = std::pow(10.0, gainDb / 40.0);
        const double sqA = std::sqrt(A);
        const double w0 = 2.0 * kPi * fc / fs;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * q);
        const double a0 = (A + 1.0) + (A - 1.0) * cw + 2.0 * sqA * alpha;
        const double invA0 = 1.0 / a0;
        b0 = (A * ((A + 1.0) - (A - 1.0) * cw + 2.0 * sqA * alpha)) * invA0;
        b1 = (2.0 * A * ((A - 1.0) - (A + 1.0) * cw)) * invA0;
        b2 = (A * ((A + 1.0) - (A - 1.0) * cw - 2.0 * sqA * alpha)) * invA0;
        a1 = (-2.0 * ((A - 1.0) + (A + 1.0) * cw)) * invA0;
        a2 = ((A + 1.0) + (A - 1.0) * cw - 2.0 * sqA * alpha) * invA0;
    }

    void setHighShelf(double fs, double fc, double q, double gainDb) noexcept
    {
        fc = std::clamp(fc, 15.0, fs * 0.45);
        const double A = std::pow(10.0, gainDb / 40.0);
        const double sqA = std::sqrt(A);
        const double w0 = 2.0 * kPi * fc / fs;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * q);
        const double a0 = (A + 1.0) - (A - 1.0) * cw + 2.0 * sqA * alpha;
        const double invA0 = 1.0 / a0;
        b0 = (A * ((A + 1.0) + (A - 1.0) * cw + 2.0 * sqA * alpha)) * invA0;
        b1 = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) * invA0;
        b2 = (A * ((A + 1.0) + (A - 1.0) * cw - 2.0 * sqA * alpha)) * invA0;
        a1 = (2.0 * ((A - 1.0) - (A + 1.0) * cw)) * invA0;
        a2 = ((A + 1.0) - (A - 1.0) * cw - 2.0 * sqA * alpha) * invA0;
    }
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

// Exact 6-Node Interactive Passive RC Tone Stack (Trapezoidal MNA Companion Model)
// Models V1a plate impedance (38k), slope resistor (R1), C1/C2/C3, Treble/Middle/Bass pots,
// 1M Volume pot loading, APOLLO (Deep cap shift) & CRESCENT (Jazz voicing)
class MnaToneStack
{
public:
    void prepare(double sampleRate) noexcept
    {
        fs = std::max(16000.0, sampleRate);
        reset();
        update(0.55, 0.50, 0.55, false, false);
    }

    void reset() noexcept
    {
        sc1 = 0.0;
        sc2 = 0.0;
        sc3 = 0.0;
    }

    void update(double trebleNorm, double midNorm, double bassNorm, bool apollo, bool crescent) noexcept
    {
        // Audio taper curves matching classic vintage CTS potentiometers
        const double t = std::clamp(trebleNorm, 0.0, 1.0);
        const double m = std::pow(std::clamp(midNorm, 0.0, 1.0), 1.35);
        const double l = std::pow(std::clamp(bassNorm, 0.0, 1.0), 1.65);

        // Component values (Skyliner / SSS clean topology)
        const double Rs  = 38000.0;                            // V1a plate output impedance
        const double R1  = crescent ? 150000.0 : 100000.0;     // Slope resistor
        const double Rt  = 250000.0;                           // Treble pot
        const double Rb  = 250000.0;                           // Bass pot
        const double Rm  = 100000.0;                           // Mid pot
        const double RL  = 1000000.0;                          // 1M Volume pot load

        const double Rtt = (1.0 - t) * Rt + 250.0;             // Treble top segment
        const double Rtb = t * Rt + 250.0;                     // Treble bottom segment
        const double Rba = l * Rb + 500.0;                     // Bass rheostat
        const double Rmi = m * Rm + 500.0;                     // Mid rheostat

        const double C1  = apollo ? 500.0e-12 : (crescent ? 240.0e-12 : 330.0e-12);
        const double C2  = apollo ? 0.100e-6  : 0.047e-6;
        const double C3  = apollo ? 0.047e-6  : 0.022e-6;

        Gs  = 1.0 / Rs;
        Gc1 = 2.0 * C1 * fs;
        Gc2 = 2.0 * C2 * fs;
        Gc3 = 2.0 * C3 * fs;

        const double G1  = 1.0 / R1;
        const double Gtt = 1.0 / Rtt;
        const double Gtb = 1.0 / Rtb;
        const double GL  = 1.0 / RL;
        const double Gba = 1.0 / Rba;
        const double Gmi = 1.0 / Rmi;

        // Build 6x6 Conductance Matrix G (Nodes: 0=Vsrc, 1=Va, 2=Vb, 3=Vw/Out, 4=Vc, 5=Vd)
        double G[6][6] {};
        auto stamp = [&G](int p, int q, double gVal)
        {
            G[p][p] += gVal;
            G[q][q] += gVal;
            G[p][q] -= gVal;
            G[q][p] -= gVal;
        };

        G[0][0] += Gs;           // Rs to Vin
        stamp(0, 1, G1);         // R1
        stamp(0, 2, Gc1);        // C1
        stamp(1, 4, Gc2);        // C2
        stamp(1, 5, Gc3);        // C3
        stamp(2, 3, Gtt);        // Treble top
        stamp(3, 4, Gtb);        // Treble bottom
        G[3][3] += GL;           // Volume pot load to GND
        stamp(4, 5, Gba);        // Bass pot
        G[5][5] += Gmi;          // Mid pot to GND

        // Invert 6x6 SPD matrix via Gauss-Jordan with partial pivoting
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

        // Precompute 4x4 response matrix K mapping [Vin, sc1, sc2, sc3] -> [vc1, vc2, vc3, vOut]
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

        fillRow(0, 0, 2); // vc1 = v0 - v2
        fillRow(1, 1, 4); // vc2 = v1 - v4
        fillRow(2, 1, 5); // vc3 = v1 - v5
        fillRow(3, 3, -1); // vOut = v3
    }

    inline float process(float in) noexcept
    {
        const double x   = static_cast<double>(in);
        const double vc1 = K[0][0] * x + K[0][1] * sc1 + K[0][2] * sc2 + K[0][3] * sc3;
        const double vc2 = K[1][0] * x + K[1][1] * sc1 + K[1][2] * sc2 + K[1][3] * sc3;
        const double vc3 = K[2][0] * x + K[2][1] * sc1 + K[2][2] * sc2 + K[2][3] * sc3;
        const double vo  = K[3][0] * x + K[3][1] * sc1 + K[3][2] * sc2 + K[3][3] * sc3;

        sc1 = 2.0 * Gc1 * vc1 - sc1;
        sc2 = 2.0 * Gc2 * vc2 - sc2;
        sc3 = 2.0 * Gc3 * vc3 - sc3;

        // Compensate passive insertion loss (~-12 dB at noon) for unified gain staging
        return static_cast<float>(vo * 3.85);
    }

private:
    double fs  = 192000.0;
    double Gs  = 1.0 / 38000.0;
    double Gc1 = 0.0, Gc2 = 0.0, Gc3 = 0.0;
    double sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
    double K[4][4] {};
};

// 32-Stage Dispersive Physical Spring Reverb Tank (1x native rate)
// Two parallel dispersive spring chains (16+16 cascaded 1st-order allpass stages)
// + dual tank delay loops + magnetic transducer drive saturation
class TubeSpringReverb
{
public:
    void prepare(double sampleRate)
    {
        fs = std::max(8000.0, sampleRate);
        preHPF.setHighPass(fs, 190.0, 0.707);
        preLPF.setOnePoleLP(fs, 4800.0);
        tankTiltLPF.setOnePoleLP(fs, 3600.0);
        preHPF.reset();
        preLPF.reset();
        tankTiltLPF.reset();

        sendSmooth.prepare(fs, 0.012);
        returnSmooth.prepare(fs, 0.012);

        const std::array<double, 4> delayMs { 31.3, 39.7, 27.1, 46.3 };
        for (size_t i = 0; i < 4; ++i)
        {
            const size_t len = std::max<size_t>(32, static_cast<size_t>(delayMs[i] * 0.001 * fs));
            delayBuf[i].assign(len, 0.0f);
            delayIdx[i] = 0;
            dampLP[i] = 0.0f;
        }

        dispStateA.fill(0.0f);
        dispStateB.fill(0.0f);
    }

    void reset() noexcept
    {
        preHPF.reset();
        preLPF.reset();
        tankTiltLPF.reset();
        for (auto& b : delayBuf) std::fill(b.begin(), b.end(), 0.0f);
        dampLP.fill(0.0f);
        dispStateA.fill(0.0f);
        dispStateB.fill(0.0f);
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

    inline float process(float dry) noexcept
    {
        const float send = sendSmooth.next();
        const float ret  = returnSmooth.next();

        const float filtered = preLPF.process(preHPF.process(dry));
        // 12AT7 spring driver + magnetic input transducer saturation
        const float drive = (send > 0.0005f)
            ? (std::tanh(filtered * (send * 2.45f) + 0.04f * filtered * filtered) * 0.72f)
            : 0.0f;

        // Spring A (16-stage dispersive allpass chain, a = 0.65 -> crisp metallic drip)
        float springA = drive + dampLP[0] * 0.76f;
        constexpr float coeffA = 0.65f;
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
        dampLP[0] = outA * 0.70f + dampLP[0] * 0.30f;

        // Spring B (16-stage dispersive allpass chain, a = 0.71 -> deeper secondary spring)
        float springB = drive * 0.92f + dampLP[1] * 0.79f;
        constexpr float coeffB = 0.71f;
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
        dampLP[1] = outB * 0.68f + dampLP[1] * 0.32f;

        // Secondary tank body resonances (subtle tail density)
        float bodySum = 0.0f;
        for (size_t i = 2; i < 4; ++i)
        {
            auto& buf = delayBuf[i];
            size_t& idx = delayIdx[i];
            const float delayed = buf[idx];
            dampLP[i] = delayed * 0.66f + dampLP[i] * 0.34f;
            buf[idx] = (outA + outB) * 0.25f + dampLP[i] * 0.72f;
            if (++idx >= buf.size()) idx = 0;
            bodySum += delayed;
        }

        const float tankOut = tankTiltLPF.process((outA * 0.44f + outB * 0.40f + bodySum * 0.14f));
        return dry + tankOut * (ret * 0.68f);
    }

private:
    static constexpr size_t kDispStages = 32; // 32 + 32 = 64-stage dispersive physical spring tank

    double fs = 48000.0;
    Biquad preHPF, preLPF, tankTiltLPF;
    OnePoleSmooth sendSmooth, returnSmooth;
    std::array<std::vector<float>, 4> delayBuf;
    std::array<size_t, 4> delayIdx { 0, 0, 0, 0 };
    std::array<float, 4>  dampLP { 0.0f, 0.0f, 0.0f, 0.0f };
    std::array<float, kDispStages> dispStateA {};
    std::array<float, kDispStages> dispStateB {};
};

// Dynamic Closed-Back 4x12 Cabinet + Voice-Coil Thermal Compression + Cone Excursion Nonlinearity
class Closed4x12DynamicCab
{
public:
    void prepare(double fs) noexcept
    {
        fs = std::max(8000.0, fs);
        hpf1.setHighPass(fs, 72.0, 0.541);
        hpf2.setHighPass(fs, 72.0, 1.307);
        cabThump.setPeak(fs, 108.0, 1.35, 3.0);
        boxMud.setPeak(fs, 265.0, 1.80, -2.2);
        driverMid.setPeak(fs, 780.0, 0.95, 1.8);
        baffleDip.setPeak(fs, 1580.0, 4.60, -5.2);
        micBite.setPeak(fs, 2450.0, 1.65, 2.6);
        coneEdgeDip.setPeak(fs, 3280.0, 4.00, -5.8);
        micPres.setPeak(fs, 4350.0, 1.85, 2.8);
        grilleFizz.setPeak(fs, 5350.0, 4.20, -4.5);
        lpf1.setLowPass(fs, 5850.0, 0.76);
        lpf2.setLowPass(fs, 6700.0, 0.707);

        bleedLPF.setOnePoleLP(fs, 2850.0);
        coneLfLPF.setOnePoleLP(fs, 165.0);

        thermAtk = static_cast<float>(std::exp(-1.0 / (0.380 * fs)));
        thermRel = static_cast<float>(std::exp(-1.0 / (1.200 * fs)));

        tap1Samples = std::clamp(static_cast<float>(0.00038 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tap2Samples = std::clamp(static_cast<float>(0.00112 * fs), 1.0f, static_cast<float>(kBufSize - 2));
        tap3Samples = std::clamp(static_cast<float>(0.00174 * fs), 1.0f, static_cast<float>(kBufSize - 2));

        reset();
    }

    void reset() noexcept
    {
        hpf1.reset(); hpf2.reset(); cabThump.reset(); boxMud.reset();
        driverMid.reset(); baffleDip.reset(); micBite.reset(); coneEdgeDip.reset();
        micPres.reset(); grilleFizz.reset(); lpf1.reset(); lpf2.reset();
        bleedLPF.reset();
        coneLfLPF.reset();
        erBuf.fill(0.0f);
        erWriteIdx = 0;
        thermalEnv = 0.0f;
    }

    inline float process(float x) noexcept
    {
        // Voice-coil thermal compression + LF cone suspension stiffness (Duffing) nonlinearity
        const float energy = x * x;
        const float tCoeff = (energy > thermalEnv) ? thermAtk : thermRel;
        thermalEnv = tCoeff * thermalEnv + (1.0f - tCoeff) * energy;
        const float thermalScale = 1.0f / (1.0f + std::min(0.16f, thermalEnv * 0.14f));
        const float coneIn = x * thermalScale;

        const float lf = coneLfLPF.process(coneIn);
        const float hf = coneIn - lf;
        const float lfDuffing = lf / (1.0f + 0.065f * lf * lf);
        const float mechOut = lfDuffing + hf;
        x = (mechOut + 0.018f * mechOut * mechOut) / (1.0f + 0.040f * std::fabs(mechOut));

        x = hpf1.process(x);
        x = hpf2.process(x);
        x = cabThump.process(x);
        x = boxMud.process(x);
        x = driverMid.process(x);
        x = baffleDip.process(x);
        x = micBite.process(x);
        x = coneEdgeDip.process(x);
        x = micPres.process(x);
        x = grilleFizz.process(x);
        x = lpf1.process(x);
        const float direct = lpf2.process(x);

        erBuf[erWriteIdx] = direct;
        const float t1 = readTap(tap1Samples);
        const float t2 = readTap(tap2Samples);
        const float t3 = readTap(tap3Samples);
        erWriteIdx = (erWriteIdx + 1) & kBufMask;

        const float adjacentBleed = bleedLPF.process(t2 * 0.13f - t3 * 0.10f);
        const float out = direct - (t1 * 0.14f) + adjacentBleed;
        return out * 0.96f;
    }

private:
    static constexpr size_t kBufSize = 512;
    static constexpr size_t kBufMask = kBufSize - 1;

    inline float readTap(float delaySamples) const noexcept
    {
        const size_t dInt = static_cast<size_t>(delaySamples);
        const float frac  = delaySamples - static_cast<float>(dInt);
        const size_t idx0 = (erWriteIdx - dInt) & kBufMask;
        const size_t idx1 = (idx0 - 1) & kBufMask;
        return erBuf[idx0] + frac * (erBuf[idx1] - erBuf[idx0]);
    }

    Biquad hpf1, hpf2, cabThump, boxMud, driverMid, baffleDip;
    Biquad micBite, coneEdgeDip, micPres, grilleFizz, lpf1, lpf2;
    Biquad bleedLPF, coneLfLPF;

    std::array<float, kBufSize> erBuf {};
    size_t erWriteIdx = 0;
    float  tap1Samples = 18.0f;
    float  tap2Samples = 54.0f;
    float  tap3Samples = 84.0f;
    float  thermAtk = 0.999f;
    float  thermRel = 0.9998f;
    float  thermalEnv = 0.0f;
};

struct AmpParams
{
    bool  fetOn      = false;
    float fetGain    = 4.5f;
    float volume     = 5.5f;
    bool  shine      = false;
    bool  apollo     = false;
    int   mode       = 0;
    float treble     = 5.5f;
    float middle     = 5.0f;
    float bass       = 5.5f;
    int   highFilter = 3;
    int   lowFilter  = 6;
    float master     = 6.0f;
    float presence   = 4.0f;
};

// High-Voltage 12AX7 Triode Stage with 3-Iteration Newton-Raphson ZDF Grid-Conduction Solver,
// Coupling-Cap Charge Memory, ADAA-1 Plate Saturation & B+ Rail Scaling
struct TriodeStage
{
    float    gridCapV = 0.0f;
    float    atk      = 0.99f;
    float    rel      = 0.9995f;
    Biquad   millerLPF;
    Biquad   couplingHPF;
    AdaaTanh adaaPlate;

    void prepare(double fs, double millerHz, double hpHz) noexcept
    {
        atk = static_cast<float>(std::exp(-1.0 / (0.0014 * fs)));
        rel = static_cast<float>(std::exp(-1.0 / (0.068  * fs)));
        millerLPF.setOnePoleLP(fs, millerHz);
        couplingHPF.setOnePoleHP(fs, hpHz);
        reset();
    }

    void reset() noexcept
    {
        gridCapV = 0.0f;
        millerLPF.reset();
        couplingHPF.reset();
        adaaPlate.reset();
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

    inline float process(float in, float drive, float asym, float gridThresh, float outScale, float railScale) noexcept
    {
        const float pre = millerLPF.process(in * drive);
        const double rScale = std::max(0.5, static_cast<double>(railScale));
        const double vThresh = static_cast<double>(gridThresh) * rScale;

        // 3-iteration Newton-Raphson ZDF solver for instantaneous 68k grid-stopper + diode conduction
        // Solves: F(vg) = vg + rGrid * gGrid * softplus(kG * (vg - vThresh)) - vIn = 0
        const double vIn = static_cast<double>(pre) - static_cast<double>(gridCapV);
        constexpr double rgGg = 0.58;
        constexpr double kG   = 5.2;

        double vg = vIn;
        for (int iter = 0; iter < 3; ++iter)
        {
            const double u  = kG * (vg - vThresh);
            const double ig = rgGg * safeSoftplus(u);
            const double f  = vg + ig - vIn;
            const double df = 1.0 + rgGg * kG * safeSigmoid(u); // always >= 1.0
            vg -= f / df;
        }

        // Update coupling capacitor grid-blocking charge memory
        const double gridCurrent = std::max(0.0, vIn - vg);
        const float  capTarget   = static_cast<float>(gridCurrent * 0.72);
        const float  coeff       = (capTarget > gridCapV) ? atk : rel;
        gridCapV = coeff * gridCapV + (1.0f - coeff) * capTarget;

        // Smooth Koren-style asymmetric plate transfer with ADAA-1 anti-aliasing
        const double vNorm   = vg / rScale;
        const double cathode = vNorm / (1.0 + 0.08 * std::fabs(vNorm));
        const double shifted = cathode + static_cast<double>(asym) * cathode * cathode;
        const float  plate   = adaaPlate.process(shifted)
                             - asym * 0.14f * static_cast<float>(std::tanh(cathode * cathode));
        return couplingHPF.process(plate * outScale * static_cast<float>(rScale));
    }
};

class AmpCore
{
public:
    void prepare(double oversampledRate) noexcept
    {
        fs = std::max(16000.0, oversampledRate);

        inputGridLPF.setOnePoleLP(fs, 14500.0);
        fetHPF.setOnePoleHP(fs, 75.0);
        fetDrainHPF.setOnePoleHP(fs, 20.0);

        v1aStage.prepare(fs, 12800.0, 18.0);
        v1bStage.prepare(fs, 11800.0, 18.0);
        toneStack.prepare(fs);

        lnfbBandLPF.setOnePoleLP(fs, 7500.0);
        lnfbSmoothLPF.setHighShelf(fs, 6000.0, 0.707, -1.5);

        shimmerFilter.setHighShelf(fs, 4500.0, 0.707, 1.5);

        otFluxLPF.setOnePoleLP(fs, 72.0);
        otSubTightHPF.setOnePoleHP(fs, 40.0);
        ulResPeak.setPeak(fs, 95.0, 1.4, 2.0);
        ulInductance.setHighShelf(fs, 3200.0, 0.707, 1.8);

        gnfbLPF.setOnePoleLP(fs, 14000.0);

        lnfbAtk = std::exp(-1.0 / (0.003 * fs));
        lnfbRel = std::exp(-1.0 / (0.060 * fs));

        // Multi-Node B+1..B+4 RC decoupling time constants (solid-state rectified 150W)
        b1Atk = static_cast<float>(std::exp(-1.0 / (0.005 * fs)));
        b1Rel = static_cast<float>(std::exp(-1.0 / (0.095 * fs)));
        b2Coeff = static_cast<float>(std::exp(-1.0 / (0.018 * fs)));
        b3Coeff = static_cast<float>(std::exp(-1.0 / (0.045 * fs)));
        b4Coeff = static_cast<float>(std::exp(-1.0 / (0.090 * fs)));

        fetMixSmooth.prepare(fs, 0.010);
        fetDriveSmooth.prepare(fs, 0.012);
        volGainSmooth.prepare(fs, 0.012);
        masterGainSmooth.prepare(fs, 0.012);
        pabMixSmooth.prepare(fs, 0.010);
        shineMixSmooth.prepare(fs, 0.012);

        reset();
        forceUpdate = true;
    }

    void reset() noexcept
    {
        inputGridLPF.reset(); fetHPF.reset(); fetDrainHPF.reset();
        v1aStage.reset(); v1bStage.reset();
        toneStack.reset();
        shineShelf.reset(); crescentTilt.reset();
        shimmerFilter.reset(); lowStepShelf.reset(); highStepLPF.reset();
        lnfbBandLPF.reset(); lnfbSmoothLPF.reset();
        otFluxLPF.reset(); otSubTightHPF.reset();
        ulResPeak.reset(); ulInductance.reset();
        gnfbLPF.reset(); gnfbPresenceCut.reset(); presencePostTrim.reset();

        adaaFet.reset();
        adaaPiPos.reset();
        adaaPiNeg.reset();
        adaaOtFlux.reset();

        lnfbEnv       = 0.0f;
        b1Sag = b2Sag = b3Sag = b4Sag = 0.0f;
        v1bFbState    = 0.0f;
        otFbState     = 0.0f;
        otPrevH       = 0.0f;
        otMirr        = 0.0f;
        ulScreenState = 0.0f;
    }

    void updateParameters(const AmpParams& p) noexcept
    {
        const float v = p.volume * 0.1f;
        const float m = p.master * 0.1f;

        const float targetFetMix   = p.fetOn ? 1.0f : 0.0f;
        const float targetFetDrive = 1.0f + p.fetGain * 0.30f;
        const float targetVolGain  = 0.06f + 3.8f * (v * v);
        const float targetMstGain  = 0.04f + 2.8f * (m * m);
        const float targetPabMix   = (p.mode == 1) ? 1.0f : 0.0f;
        const float targetShineMix = p.shine ? 1.0f : 0.0f;

        if (forceUpdate)
        {
            fetMixSmooth.setImmediate(targetFetMix);
            fetDriveSmooth.setImmediate(targetFetDrive);
            volGainSmooth.setImmediate(targetVolGain);
            masterGainSmooth.setImmediate(targetMstGain);
            pabMixSmooth.setImmediate(targetPabMix);
            shineMixSmooth.setImmediate(targetShineMix);
        }
        else
        {
            fetMixSmooth.setTarget(targetFetMix);
            fetDriveSmooth.setTarget(targetFetDrive);
            volGainSmooth.setTarget(targetVolGain);
            masterGainSmooth.setTarget(targetMstGain);
            pabMixSmooth.setTarget(targetPabMix);
            shineMixSmooth.setTarget(targetShineMix);
        }

        const bool eqChanged = forceUpdate ||
            p.treble != last.treble || p.middle != last.middle || p.bass != last.bass ||
            p.shine != last.shine || p.apollo != last.apollo || p.mode != last.mode ||
            p.volume != last.volume;

        if (eqChanged)
        {
            const double t   = static_cast<double>(p.treble) * 0.1;
            const double mid = static_cast<double>(p.middle) * 0.1;
            const double b   = static_cast<double>(p.bass)   * 0.1;

            toneStack.update(t, mid, b, p.apollo, p.mode == 2);

            const double shineAmt = (1.0 - std::pow(static_cast<double>(v), 0.75)) * 7.5;
            shineShelf.setHighShelf(fs, 2600.0, 0.65, shineAmt);

            const double cresDb = (p.mode == 2) ? -2.4 : 0.0;
            crescentTilt.setHighShelf(fs, 1400.0, 0.62, cresDb);
        }

        if (forceUpdate || p.lowFilter != last.lowFilter)
        {
            static constexpr std::array<double, 11> lowDb { -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0 };
            static constexpr std::array<double, 11> lowFc { 140., 132., 125., 118., 112., 105., 100., 96., 92., 88., 84. };
            const size_t idx = static_cast<size_t>(std::clamp(p.lowFilter - 1, 0, 10));
            lowStepShelf.setLowShelf(fs, lowFc[idx], 0.72, lowDb[idx]);
        }

        if (forceUpdate || p.highFilter != last.highFilter)
        {
            static constexpr std::array<double, 11> highFc {
                18000.0, 13500.0, 10500.0, 8200.0, 6500.0, 5200.0, 4200.0, 3450.0, 2900.0, 2500.0, 2150.0
            };
            const size_t idx = static_cast<size_t>(std::clamp(p.highFilter - 1, 0, 10));
            highStepLPF.setOnePoleLP(fs, highFc[idx]);
        }

        if (forceUpdate || p.presence != last.presence)
        {
            const double pr = static_cast<double>(p.presence) * 0.1;
            gnfbPresenceCut.setHighShelf(fs, 2100.0, 0.70, -pr * 7.5);
            presencePostTrim.setHighShelf(fs, 2300.0, 0.72, pr * 3.6);
        }

        last = p;
        forceUpdate = false;
    }

    inline float processSample(float in) noexcept
    {
        const float safeIn = inputGridLPF.process(std::clamp(in, -24.0f, 24.0f));

        // Normalized B+ rail voltages derived from multi-node RC ladder
        const float railPower = 1.0f - std::clamp(b1Sag * 0.055f, 0.0f, 0.105f);
        const float railPI    = 1.0f - std::clamp(b3Sag * 0.040f, 0.0f, 0.065f);
        const float railPre   = 1.0f - std::clamp(b4Sag * 0.025f, 0.0f, 0.040f);

        // 1. Switchable JFET Input Boost (75Hz HPF + ADAA-1 Square-Law JFET)
        const float fetMix   = fetMixSmooth.next();
        const float fetDrive = fetDriveSmooth.next();
        const float fetIn    = fetHPF.process(safeIn) * fetDrive * 0.72f;
        const double fetSq   = static_cast<double>(fetIn) + 0.085 * static_cast<double>(fetIn * fetIn);
        const float fetOut   = fetDrainHPF.process(adaaFet.process(fetSq) * 1.28f);
        float x = safeIn * (1.0f - fetMix) + fetOut * fetMix;

        // 2. V1a High-Voltage 12AX7 Triode (ADAA-1 + Grid-Current Bias Shift + B+4 Rail)
        x = v1aStage.process(x, 1.15f, 0.08f, 0.38f, 1.45f, railPre);

        // 3. Exact 6-Node Interactive MNA Passive RC Tone Stack + SHINE / APOLLO / FULL-HALF-CRESCENT
        {
            const float dryHalf = x;
            float eq = toneStack.process(x);
            eq = crescentTilt.process(eq);

            const float pabMix = pabMixSmooth.next();
            const float pabOut = (dryHalf * 0.80f + eq * 0.20f) * 2.15f;
            x = eq * (1.0f - pabMix) + pabOut * pabMix;

            const float preShine  = x * volGainSmooth.next();
            const float postShine = shineShelf.process(preShine);
            const float sMix      = shineMixSmooth.next();
            x = preShine * (1.0f - sMix) + postShine * sMix;
        }

        // 4. V1b 12AX7 Triode + Real 220k Local Negative Feedback (LNFB) Loop
        {
            const float absX  = std::fabs(x);
            const float coeff = (absX > lnfbEnv) ? static_cast<float>(lnfbAtk) : static_cast<float>(lnfbRel);
            lnfbEnv = coeff * lnfbEnv + (1.0f - coeff) * absX;

            const float fbReduction = 1.0f / (1.0f + lnfbEnv * 0.24f);
            const float v1bIn  = (x - v1bFbState * 0.22f) * fbReduction;
            const float v1bOut = v1bStage.process(v1bIn, 1.02f, 0.05f, 0.42f, 1.56f, railPre);
            v1bFbState = lnfbBandLPF.process(v1bOut);

            const float smoothMix = std::clamp(lnfbEnv * 0.36f, 0.0f, 0.55f);
            const float damped    = lnfbSmoothLPF.process(v1bOut);
            x = v1bOut * (1.0f - smoothMix) + damped * smoothMix;
        }

        // 5. Inductorless 11-Step High & Low Filters
        x = shimmerFilter.process(x);
        x = highStepLPF.process(x);
        x = lowStepShelf.process(x);

        // 6. LTP Phase Inverter + 150W 6550A Ultra-Linear Push-Pull + OT Hysteresis + Reactive GNFB
        {
            const float piIn = (x * masterGainSmooth.next()) / railPI;

            const float piPos  = adaaPiPos.process(static_cast<double>(piIn) * 0.58 + 0.025 * static_cast<double>(piIn * piIn));
            const float piNeg  = adaaPiNeg.process(-static_cast<double>(piIn) * 0.56 + 0.020 * static_cast<double>(piIn * piIn));
            const float piDiff = (piPos - piNeg) * 0.96f * railPI;

            const float fbRaw    = gnfbLPF.process(otFbState);
            const float fbShaped = gnfbPresenceCut.process(fbRaw);
            const float pwrIn    = piDiff - fbShaped * 0.22f;

            // Update Multi-Node B+1 -> B+2 -> B+3 -> B+4 RC Power Supply Ladder
            const float pwrDraw = std::fabs(pwrIn);
            const float b1C = (pwrDraw > b1Sag) ? b1Atk : b1Rel;
            b1Sag = b1C * b1Sag + (1.0f - b1C) * pwrDraw;
            b2Sag = b2Coeff * b2Sag + (1.0f - b2Coeff) * b1Sag;
            b3Sag = b3Coeff * b3Sag + (1.0f - b3Coeff) * b2Sag;
            b4Sag = b4Coeff * b4Sag + (1.0f - b4Coeff) * b3Sag;

            // 6550A Ultra-Linear (40% OT Screen Tap Local Feedback) Dual-Branch Push-Pull Stage
            constexpr float headroom = 2.48f;
            const float screenRail   = 1.0f - std::clamp(b2Sag * 0.045f, 0.0f, 0.085f);
            const float ulDrive      = pwrIn - ulScreenState * 0.11f;
            const float scaled       = (ulDrive * railPower * screenRail) / headroom;
            const float posHalf      = std::max(0.0f, scaled);
            const float negHalf      = std::max(0.0f, -scaled);
            const float posOut       = (posHalf + 0.046f * posHalf * posHalf * posHalf) / std::sqrt(1.0f + posHalf * posHalf);
            const float negOut       = (negHalf + 0.040f * negHalf * negHalf * negHalf) / std::sqrt(1.0f + negHalf * negHalf * 1.02f);
            const float pwrOut       = (posOut - negOut) * headroom * 0.90f;
            ulScreenState            = pwrOut * 0.40f;

            // Output Transformer Jiles-Atherton-Inspired Magnetic Hysteresis & Core Saturation
            const float lfFlux = otFluxLPF.process(pwrOut);
            const float hfPass = pwrOut - lfFlux;

            const double H   = static_cast<double>(lfFlux) * 0.78;
            const double dH  = H - static_cast<double>(otPrevH);
            otPrevH = static_cast<float>(H);

            const double mAn    = static_cast<double>(adaaOtFlux.process(H + 0.16 * static_cast<double>(otMirr)));
            const double dir    = (dH >= 0.0) ? 1.0 : -1.0;
            const double deltaM = mAn - static_cast<double>(otMirr);
            const double dmIrr  = (dir * deltaM > 0.0) ? (deltaM * std::min(1.0, std::fabs(dH) * 2.4)) : 0.0;
            otMirr = static_cast<float>(std::clamp((static_cast<double>(otMirr) + dmIrr * 0.65) * 0.99985, -1.25, 1.25));

            const float lfSat = static_cast<float>(0.36 * mAn + 0.64 * static_cast<double>(otMirr)) / 0.78f;
            float otOut = otSubTightHPF.process(lfSat + hfPass);

            // Reactive 4x12 Speaker Impedance Coupled INSIDE the Global NFB Loop
            otOut = ulResPeak.process(otOut);
            otOut = ulInductance.process(otOut);
            otFbState = otOut;

            x = presencePostTrim.process(otOut);
        }

        return x;
    }

private:
    double    fs = 384000.0;
    AmpParams last;
    bool      forceUpdate = true;

    Biquad       inputGridLPF, fetHPF, fetDrainHPF;
    TriodeStage  v1aStage, v1bStage;
    MnaToneStack toneStack;
    Biquad       shineShelf, crescentTilt;
    Biquad       shimmerFilter, lowStepShelf, highStepLPF;
    Biquad       lnfbBandLPF, lnfbSmoothLPF;
    Biquad       otFluxLPF, otSubTightHPF, ulResPeak, ulInductance;
    Biquad       gnfbLPF, gnfbPresenceCut, presencePostTrim;

    AdaaTanh adaaFet, adaaPiPos, adaaPiNeg, adaaOtFlux;

    OnePoleSmooth fetMixSmooth, fetDriveSmooth, volGainSmooth, masterGainSmooth, pabMixSmooth, shineMixSmooth;

    double lnfbAtk = 0.99, lnfbRel = 0.999;
    float  b1Atk = 0.99f, b1Rel = 0.999f;
    float  b2Coeff = 0.999f, b3Coeff = 0.9995f, b4Coeff = 0.9998f;
    float  lnfbEnv       = 0.0f;
    float  b1Sag         = 0.0f;
    float  b2Sag         = 0.0f;
    float  b3Sag         = 0.0f;
    float  b4Sag         = 0.0f;
    float  v1bFbState    = 0.0f;
    float  otFbState     = 0.0f;
    float  otPrevH       = 0.0f;
    float  otMirr        = 0.0f;
    float  ulScreenState = 0.0f;
};
} // namespace LunaticDSP

// =============================================================================
// 3. AUDIO PROCESSOR DECLARATION
// =============================================================================
class LunaticToneMachineAudioProcessor : public juce::AudioProcessor
{
public:
    LunaticToneMachineAudioProcessor();
    ~LunaticToneMachineAudioProcessor() override = default;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Lunatic Tone Machine"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 1.5; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState apvts;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    // 8x polyphase IIR oversampling (order 3) for ultra-clean ZDF triode, LTP, 6550A UL & JA hysteresis
    juce::dsp::Oversampling<float> oversampler {
        1, 3, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true
    };

    LunaticDSP::AmpCore                ampCore;
    LunaticDSP::TubeSpringReverb       reverb;
    LunaticDSP::Closed4x12DynamicCab   cabSim;

    juce::AudioBuffer<float> monoWorkBuffer;
    int preparedMaxBlock = 512;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> inputTrimGain;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> outVolGain;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> cabMixSmooth;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> powerSmooth;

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
    std::atomic<float>* pCabOn      = nullptr;
    std::atomic<float>* pOutVol     = nullptr;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LunaticToneMachineAudioProcessor)
};

// =============================================================================
// 4. UI HARDWARE RENDERING HELPERS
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
        const float a = juce::MathConstants<float>::twoPi * (static_cast<float>(i) / 6.0f) + 0.5235988f;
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

inline void drawChromeBatLever(juce::Graphics& g, float cx, float cy, int pos)
{
    drawHexNut(g, cx, cy, 7.6f);
    g.setColour(juce::Colour(0xff12151a));
    g.fillEllipse(cx - 4.1f, cy - 4.1f, 8.2f, 8.2f);
    g.setColour(juce::Colour(0xff525b69));
    g.drawEllipse(cx - 4.1f, cy - 4.1f, 8.2f, 8.2f, 0.7f);

    if (pos == 0)
    {
        juce::ColourGradient cap(juce::Colour(0xfff8fafc), cx - 3.0f, cy - 3.0f,
                                 juce::Colour(0xff5b6472), cx + 3.0f, cy + 3.0f, false);
        g.setGradientFill(cap);
        g.fillEllipse(cx - 4.0f, cy - 4.0f, 8.0f, 8.0f);
        g.setColour(juce::Colour(0xff232830));
        g.drawEllipse(cx - 4.0f, cy - 4.0f, 8.0f, 8.0f, 0.8f);
        return;
    }

    const float tipY = (pos < 0) ? (cy - 14.5f) : (cy + 14.5f);
    g.setColour(juce::Colours::black.withAlpha(0.45f));
    g.drawLine(cx + 1.5f, cy + 1.5f, cx + 1.5f, tipY + 1.5f, 4.2f);

    juce::ColourGradient bat(juce::Colour(0xfff8fafc), cx - 2.0f, cy,
                             juce::Colour(0xff6b7585), cx + 2.0f, tipY, false);
    g.setGradientFill(bat);
    g.drawLine(cx, cy, cx, tipY, 3.8f);
    g.fillEllipse(cx - 3.1f, tipY - 3.1f, 6.2f, 6.2f);
    g.setColour(juce::Colour(0xff2b313b));
    g.drawEllipse(cx - 3.1f, tipY - 3.1f, 6.2f, 6.2f, 0.75f);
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

inline void drawCrescentMoon(juce::Graphics& g, float cx, float cy, float r)
{
    constexpr float kTwoPi = juce::MathConstants<float>::twoPi;
    constexpr float kPiF   = juce::MathConstants<float>::pi;

    const float outerStart = kPiF - 0.47f;
    const float outerEnd   = kTwoPi + 0.47f;
    const float innerCx    = cx + r * 0.64f;
    const float innerR     = r * 0.91f;
    const float innerStart = kTwoPi - 0.22f;
    const float innerEnd   = kPiF + 0.22f;

    juce::Path cres;
    cres.addCentredArc(cx, cy, r, r, 0.0f, outerStart, outerEnd, true);
    cres.addCentredArc(innerCx, cy, innerR, innerR, 0.0f, innerStart, innerEnd, false);
    cres.closeSubPath();
    g.fillPath(cres);
}
} // namespace LunaticUI

// =============================================================================
// 5. CUSTOM LOOK & FEEL (VINTAGE HAT KNOBS) & INTERACTIVE COMPONENTS
// =============================================================================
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
        const float dbMin    = static_cast<float>(slider.getProperties().getWithDefault("dbMin", -12.0));
        const float dbMax    = static_cast<float>(slider.getProperties().getWithDefault("dbMax", 12.0));

        const float rInner = compact ? 18.8f : 21.8f;
        const float rOuter = compact ? 21.4f : 24.6f;
        const float rDot   = compact ? 20.0f : 23.0f;
        const float angle  = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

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
            const int minLabel = static_cast<int>(std::round(dbMin));
            const int maxLabel = static_cast<int>(std::round(dbMax));
            g.setFont(LunaticCompat::makeFont(7.0f, true));
            g.setColour(juce::Colour(0xff7c8798));
            g.drawText(juce::String(minLabel), static_cast<int>(cx - 48), static_cast<int>(cy + 10), 24, 12, juce::Justification::centredRight);
            g.drawText((maxLabel > 0 ? "+" : "") + juce::String(maxLabel), static_cast<int>(cx + 24), static_cast<int>(cy + 10), 26, 12, juce::Justification::centredLeft);
            if (dbMin < 0.0f && dbMax > 0.0f)
            {
                g.setColour(juce::Colour(0xffcbd5e1));
                g.drawText("0dB", static_cast<int>(cx - 14), static_cast<int>(cy - 33), 28, 12, juce::Justification::centred);
            }
        }

        const float scale   = compact ? 0.86f : 1.0f;
        const float skirtR  = 18.6f * scale;
        const float barrelR = 12.2f * scale;
        const float capR    = 9.0f * scale;

        g.setColour(juce::Colours::black.withAlpha(0.58f));
        g.fillEllipse(cx - skirtR + 1.4f * scale, cy - skirtR + 2.8f * scale, skirtR * 2.0f, skirtR * 2.0f);

        juce::ColourGradient skirtGrad(juce::Colour(0xfff8fafc), cx - skirtR, cy - skirtR,
                                       juce::Colour(0xff475569), cx + skirtR, cy + skirtR, false);
        skirtGrad.addColour(0.32, juce::Colour(0xffcbd5e1));
        skirtGrad.addColour(0.68, juce::Colour(0xff7c8594));
        g.setGradientFill(skirtGrad);
        g.fillEllipse(cx - skirtR, cy - skirtR, skirtR * 2.0f, skirtR * 2.0f);

        g.setColour(juce::Colour(0xff1e242d));
        g.drawEllipse(cx - skirtR, cy - skirtR, skirtR * 2.0f, skirtR * 2.0f, 0.9f);
        g.setColour(juce::Colours::white.withAlpha(0.42f));
        g.drawEllipse(cx - skirtR + 0.8f * scale, cy - skirtR + 0.8f * scale,
                      (skirtR - 0.8f * scale) * 2.0f, (skirtR - 0.8f * scale) * 2.0f, 0.65f);

        g.saveState();
        g.addTransform(juce::AffineTransform::rotation(angle).translated(cx, cy));

        g.setColour(juce::Colour(0xff0b0d11));
        g.fillRect(-1.15f * scale, -skirtR + 0.3f * scale,
                   2.30f * scale, skirtR - barrelR + 0.8f * scale);

        constexpr int ribs = 24;
        juce::Path flutedCone;
        for (int i = 0; i < ribs * 2; ++i)
        {
            const float a = juce::MathConstants<float>::twoPi * (static_cast<float>(i) / (ribs * 2.0f));
            const float rr = (i % 2 == 0) ? barrelR : (barrelR * 0.935f);
            const float px = std::sin(a) * rr;
            const float py = -std::cos(a) * rr;
            if (i == 0) flutedCone.startNewSubPath(px, py);
            else        flutedCone.lineTo(px, py);
        }
        flutedCone.closeSubPath();

        juce::ColourGradient coneGrad(juce::Colour(0xff3c4350), -barrelR, -barrelR,
                                      juce::Colour(0xff0b0d11), barrelR, barrelR, false);
        g.setGradientFill(coneGrad);
        g.fillPath(flutedCone);
        g.setColour(juce::Colour(0xff060709));
        g.strokePath(flutedCone, juce::PathStrokeType(0.8f));

        g.setColour(juce::Colour(0xff475569).withAlpha(0.45f));
        for (int i = 0; i < ribs; ++i)
        {
            const float a = juce::MathConstants<float>::twoPi * (static_cast<float>(i) / static_cast<float>(ribs));
            const float sx = std::sin(a);
            const float sy = -std::cos(a);
            g.drawLine(sx * (capR + 0.3f * scale), sy * (capR + 0.3f * scale),
                       sx * (barrelR - 0.3f * scale), sy * (barrelR - 0.3f * scale),
                       0.65f * scale);
        }

        g.restoreState();

        g.setColour(juce::Colour(0xff0d0f13));
        g.fillEllipse(cx - (capR + 1.0f * scale), cy - (capR + 1.0f * scale),
                      (capR + 1.0f * scale) * 2.0f, (capR + 1.0f * scale) * 2.0f);

        juce::ColourGradient capGrad(juce::Colour(0xffffffff), cx - capR, cy - capR,
                                     juce::Colour(0xff64748b), cx + capR, cy + capR, false);
        capGrad.addColour(0.5, juce::Colour(0xffcbd5e1));
        g.setGradientFill(capGrad);
        g.fillEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f);
        g.setColour(juce::Colour(0xff334155));
        g.drawEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f, 0.7f);
    }

    int getSliderPopupPlacement(juce::Slider&) override
    {
        return juce::BubbleComponent::above;
    }

    juce::Font getSliderPopupFont(juce::Slider&) override
    {
        return LunaticCompat::makeFont(10.5f, true);
    }

    void drawBubble(juce::Graphics& g, juce::BubbleComponent&,
                    const juce::Point<float>& tip, const juce::Rectangle<float>& body) override
    {
        g.setColour(juce::Colours::black.withAlpha(0.55f));
        g.fillRoundedRectangle(body.translated(0.0f, 2.0f), 4.0f);

        g.setColour(juce::Colour(0xff0d1117));
        g.fillRoundedRectangle(body, 4.0f);
        g.setColour(juce::Colour(LunaticUI::kSkyCore));
        g.drawRoundedRectangle(body, 4.0f, 1.0f);

        juce::Path pointer;
        pointer.addTriangle(tip.x - 4.0f, body.getBottom() - 0.5f,
                            tip.x + 4.0f, body.getBottom() - 0.5f,
                            tip.x, tip.y);
        g.setColour(juce::Colour(LunaticUI::kSkyCore));
        g.fillPath(pointer);
    }
};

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
        liftAmt = 0.0f;
        stopTimer();
    }

    ~RightAngleInputJackSelector() override { stopTimer(); }

    bool hitTest(int x, int y) override
    {
        return x >= 42 && x <= 130 && y >= 16 && y <= 154;
    }

    void paint(juce::Graphics& g) override
    {
        const float cx    = 97.0f;
        const float fetY  = 48.0f;
        const float normY = 118.0f;
        const bool  pwr   = isPowerOn ? isPowerOn() : true;

        drawSocket(g, cx, fetY, fetSelected, pwr, "FET");
        drawSocket(g, cx, normY, !fetSelected, pwr, "NORMAL");

        const float py    = fetY + animPos * (normY - fetY);
        const float scale = 1.0f + liftAmt * 0.14f;
        const float px    = cx - liftAmt * 10.0f;

        const float startX = px - 52.0f * scale;
        juce::Path cable;
        cable.startNewSubPath(startX, py);
        cable.cubicTo(std::max(8.0f, startX - 28.0f), py + 12.0f,
                      8.0f, 225.0f,
                      26.0f, static_cast<float>(getHeight()) + 6.0f);

        g.setColour(juce::Colours::black.withAlpha(0.50f));
        g.strokePath(cable, juce::PathStrokeType(9.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded),
                     juce::AffineTransform::translation(3.5f, 6.0f));
        g.setColour(juce::Colour(0xff111419));
        g.strokePath(cable, juce::PathStrokeType(7.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(juce::Colour(0xff3a4250).withAlpha(0.55f));
        g.strokePath(cable, juce::PathStrokeType(2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        g.saveState();
        g.addTransform(juce::AffineTransform::scale(scale).translated(px, py));

        g.setColour(juce::Colours::black.withAlpha(0.58f));
        g.fillEllipse(-15.0f + liftAmt * 7.0f, -12.0f + liftAmt * 9.0f, 36.0f, 34.0f);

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

        juce::ColourGradient capGrad(juce::Colour(0xff474f5e), -10.0f, -10.0f,
                                     juce::Colour(0xff0b0d11), 14.0f, 14.0f, true);
        g.setGradientFill(capGrad);
        g.fillEllipse(-16.5f, -16.5f, 33.0f, 33.0f);
        g.setColour(juce::Colour(0xff4d5666));
        g.drawEllipse(-16.5f, -16.5f, 33.0f, 33.0f, 1.15f);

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

    void mouseDown(const juce::MouseEvent& e) override
    {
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

    bool  fetSelected = false;
    float animPos     = 1.0f;
    float targetPos   = 1.0f;
    float liftAmt     = 0.0f;

    std::function<bool()>     isPowerOn;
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
        const float cx  = static_cast<float>(getWidth()) * 0.5f;
        const bool  pwr = isPowerOn ? isPowerOn() : true;
        const bool  lit = pwr && stateOn;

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
    juce::String              label;
    Emblem                    emblem;
    bool                      stateOn = false;
    std::function<bool()>     isPowerOn;
    juce::ParameterAttachment attachment;
};

class LunarPhaseThreeWaySwitch : public juce::Component
{
public:
    LunarPhaseThreeWaySwitch(juce::RangedAudioParameter& param,
                             std::function<bool()> isPowerOnFn)
        : isPowerOn(std::move(isPowerOnFn)),
          attachment(param, [this](float v)
                     {
                         currentPos = juce::jlimit(0, 2, static_cast<int>(std::round(v)));
                         repaint();
                     }, nullptr)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        attachment.sendInitialUpdate();
    }

    void paint(juce::Graphics& g) override
    {
        const float cx  = static_cast<float>(getWidth()) * 0.5f - 2.0f;
        const float cy  = 52.0f;
        const bool  pwr = isPowerOn ? isPowerOn() : true;

        const auto hi    = pwr ? juce::Colour(0xffe2e8f0)            : juce::Colour(0xff64748b);
        const auto skyHi = pwr ? juce::Colour(LunaticUI::kSkyBright) : juce::Colour(0xff64748b);
        const auto ambHi = pwr ? juce::Colour(LunaticUI::kAmberHi)   : juce::Colour(0xff64748b);
        const auto lo    = juce::Colour(0xff525b6a);

        g.setFont(LunaticCompat::makeFont(7.4f, true));
        g.setColour(currentPos == 0 ? hi : lo);
        g.drawText("FULL", static_cast<int>(cx - 18), 8, 36, 12, juce::Justification::centred);

        g.setFont(LunaticCompat::makeFont(6.8f, true));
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
        half.addPieSegment(cx - r, py - r, r * 2.0f, r * 2.0f,
                           juce::MathConstants<float>::pi, juce::MathConstants<float>::twoPi, 0.0f);
        g.fillPath(half);

        g.setColour(currentPos == 2 ? skyHi : juce::Colour(0xff495261));
        LunaticUI::drawCrescentMoon(g, cx + 13.0f, py, r);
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
    int                       currentPos = 0;
    std::function<bool()>     isPowerOn;
    juce::ParameterAttachment attachment;
};

class SkyBluePowerRocker : public juce::Component
{
public:
    SkyBluePowerRocker(juce::RangedAudioParameter& param, std::function<void()> onChangedFn)
        : onChanged(std::move(onChangedFn)),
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

    bool isOn() const noexcept { return powerOn; }

    void paint(juce::Graphics& g) override
    {
        const float cx = static_cast<float>(getWidth()) * 0.5f;

        LunaticUI::drawSkyLed(g, cx, 14.0f, 3.6f, powerOn);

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

        g.setColour(powerOn ? juce::Colours::white : juce::Colour(0xff1e4259));
        g.drawLine(cx, 44.0f, cx, 50.0f, 1.6f);
        g.setColour(powerOn ? juce::Colour(0xff0c4a6e) : juce::Colour(0xff9ca3af));
        g.drawEllipse(cx - 3.1f, 66.0f, 6.2f, 6.2f, 1.3f);
    }

    void mouseDown(const juce::MouseEvent&) override
    {
        attachment.setValueAsCompleteGesture(powerOn ? 0.0f : 1.0f);
    }

private:
    bool                      powerOn = true;
    std::function<void()>     onChanged;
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
        const bool  pwr    = isPowerOn ? isPowerOn() : true;
        const bool  active = pwr && cabOn;
        const float swCx   = static_cast<float>(getWidth()) * 0.5f;
        const float swCy   = 36.0f;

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
    bool                      cabOn = true;
    std::function<bool()>     isPowerOn;
    juce::ParameterAttachment attachment;
};

// =============================================================================
// 6. MAIN 3U RACK EDITOR (1160 x 396)
// =============================================================================
class LunaticToneMachineAudioProcessorEditor : public juce::AudioProcessorEditor
{
public:
    explicit LunaticToneMachineAudioProcessorEditor(LunaticToneMachineAudioProcessor& p)
        : AudioProcessorEditor(&p), processor(p)
    {
        setLookAndFeel(&lnf);

        auto isPowerOnFn = [this]() { return powerRocker ? powerRocker->isOn() : true; };

        if (auto* pwrParam = processor.apvts.getParameter("powerOn"))
        {
            powerRocker = std::make_unique<SkyBluePowerRocker>(*pwrParam, [this]() { refreshPowerDependentUI(); });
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
            const auto& [id, name, stepped] = specs[i];
            setupKnob(ampKnobs[i], id, name, stepped, false, 0.0, 10.0);
        }

        setupKnob(inputTrimKnob, "inputTrim", "LEVEL (dB)", false, true, -12.0, 12.0);
        setupKnob(outVolKnob,    "outVol",    "OUT VOL",    false, true, -24.0, 12.0);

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
        if (auto* cabParam = processor.apvts.getParameter("cabOn"))
        {
            cabSwitch = std::make_unique<LunalatorCabSwitch>(*cabParam, isPowerOnFn);
            addAndMakeVisible(*cabSwitch);
        }

        if (auto* fetParam = processor.apvts.getParameter("fetOn"))
        {
            inputJacks = std::make_unique<RightAngleInputJackSelector>(
                *fetParam, isPowerOnFn,
                [this](bool fetOn)
                {
                    const float alpha = fetOn ? 1.0f : 0.42f;
                    ampKnobs[0].slider.setAlpha(alpha);
                    ampKnobs[0].label.setAlpha(alpha);
                });
            addAndMakeVisible(*inputJacks);
        }

        // Call setSize LAST so resized() runs after all child switches & jacks exist
        setSize(1160, 396);
    }

    ~LunaticToneMachineAudioProcessorEditor() override
    {
        setLookAndFeel(nullptr);
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff08090c));

        auto drawRackChassis = [&g](float y, float h, float slotTop, float slotBot)
        {
            juce::ColourGradient earGrad(juce::Colour(0xff14171c), 0.0f, y,
                                         juce::Colour(0xff1e222a), 48.0f, y, false);
            g.setGradientFill(earGrad);
            g.fillRoundedRectangle(0.0f, y, 48.0f, h, 3.0f);
            g.fillRoundedRectangle(1112.0f, y, 48.0f, h, 3.0f);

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

            juce::ColourGradient panelGrad(juce::Colour(0xff22262e), 46.0f, y,
                                           juce::Colour(0xff101217), 46.0f, y + h, false);
            g.setGradientFill(panelGrad);
            g.fillRoundedRectangle(46.0f, y, 1068.0f, h, 2.5f);
            g.setColour(juce::Colour(0xff343943));
            g.drawRoundedRectangle(46.5f, y + 0.5f, 1067.0f, h - 1.0f, 2.0f, 1.0f);

            g.setColour(juce::Colours::white.withAlpha(0.12f));
            g.drawLine(47.0f, y + 1.2f, 1113.0f, y + 1.2f, 1.0f);

            LunaticUI::drawPanelHexScrew(g, 56.0f, y + 11.0f);
            LunaticUI::drawPanelHexScrew(g, 1104.0f, y + 11.0f);
            LunaticUI::drawPanelHexScrew(g, 56.0f, y + h - 11.0f);
            LunaticUI::drawPanelHexScrew(g, 1104.0f, y + h - 11.0f);
        };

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
        for (const auto& [txt, cx] : headers2U)
            g.drawText(txt, cx - 44, 24, 88, 14, juce::Justification::centred);

        g.setColour(juce::Colour(0xffe2e8f0));
        g.setFont(LunaticCompat::makeFont(12.5f, true));
        g.drawText("LUNATIC", 994, 54, 100, 18, juce::Justification::centred);
        g.setColour(juce::Colour(0xff94a3b8));
        g.setFont(LunaticCompat::makeFont(8.5f, true));
        g.drawText("TONE MACHINE", 994, 72, 100, 14, juce::Justification::centred);
        g.setColour(juce::Colour(LunaticUI::kSkyCore).withAlpha(0.42f));
        g.drawLine(1008.0f, 92.0f, 1080.0f, 92.0f, 0.9f);
        g.setColour(juce::Colour(0xff64748b));
        g.setFont(LunaticCompat::makeFont(7.0f, true));
        g.drawText("150W UL MODULE", 994, 96, 100, 12, juce::Justification::centred);

        g.drawText("MODULAR TUBE PREAMP  -  6550 ULTRA-LINEAR POWER SECTION", 68, 234, 430, 12, juce::Justification::centredLeft);
        g.drawText("SERIES 150  -  MK III", 940, 234, 152, 12, juce::Justification::centredRight);

        drawRackChassis(270.0f, 122.0f, 286.0f, 364.0f);

        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.22f));
        g.drawLine(60.0f, 292.0f, 1100.0f, 292.0f, 0.9f);
        g.drawLine(60.0f, 378.0f, 1100.0f, 378.0f, 0.9f);

        g.setColour(juce::Colour(0xff94a3b8).withAlpha(0.16f));
        for (float x : { 268.0f, 456.0f, 622.0f, 796.0f })
            g.drawLine(x, 298.0f, x, 372.0f, 0.9f);

        g.setColour(juce::Colour(0xff9aa5b6));
        g.setFont(LunaticCompat::makeFont(8.5f, true));
        const std::array<std::pair<const char*, int>, 5> headers1U {{
            { "TUBE LOOP", 164 }, { "INPUT TRIM", 362 }, { "CAB SIM", 539 }, { "MASTER OUT", 709 }, { "BUFFER UNIT", 954 }
        }};
        for (const auto& [txt, cx] : headers1U)
            g.drawText(txt, cx - 64, 276, 128, 12, juce::Justification::centred);

        LunaticUI::drawChromeJackSocket(g, 122.0f, 330.0f);
        LunaticUI::drawChromeJackSocket(g, 206.0f, 330.0f);
        g.setColour(juce::Colour(0xffcfd7e3));
        g.setFont(LunaticCompat::makeFont(8.2f, true));
        g.drawText("SEND",   98, 358, 48, 12, juce::Justification::centred);
        g.drawText("RETURN", 182, 358, 48, 12, juce::Justification::centred);

        const float bCx = 954.0f;
        g.setColour(juce::Colour(LunaticUI::kSkyBright).withAlpha(0.88f));
        LunaticUI::drawCrescentMoon(g, bCx - 54.0f, 322.0f, 6.2f);

        g.setColour(juce::Colour(0xffe2e8f0));
        g.setFont(LunaticCompat::makeFont(14.0f, true));
        g.drawText("LUNALATOR", static_cast<int>(bCx - 42), 313, 98, 18, juce::Justification::centred);
        g.setColour(juce::Colour(0xff7c8798));
        g.setFont(LunaticCompat::makeFont(7.0f, true));
        g.drawText("TUBE BUFFER INTERFACE", static_cast<int>(bCx - 86), 334, 172, 12, juce::Justification::centred);

        const bool pwr = powerRocker ? powerRocker->isOn() : true;
        LunaticUI::drawSkyLed(g, bCx - 22.0f, 360.0f, 2.3f, pwr);
        g.setColour(juce::Colour(0xff9aa5b6));
        g.setFont(LunaticCompat::makeFont(7.5f, true));
        g.drawText("ACTIVE", static_cast<int>(bCx - 12), 354, 48, 12, juce::Justification::centredLeft);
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

        inputTrimKnob.slider.setBounds(362 - 48, 331 - 34, 96, 68);
        inputTrimKnob.label.setBounds(362 - 40, 360, 80, 14);

        if (cabSwitch)
            cabSwitch->setBounds(539 - 36, 298, 72, 76);

        outVolKnob.slider.setBounds(709 - 48, 331 - 34, 96, 68);
        outVolKnob.label.setBounds(709 - 40, 360, 80, 14);
    }

private:
    struct KnobUnit
    {
        juce::Slider slider;
        juce::Label  label;
        std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment;
    };

    void setupKnob(KnobUnit& unit, const juce::String& paramId,
                   const juce::String& name, bool stepped, bool isDb,
                   double dbMin = -12.0, double dbMax = 12.0)
    {
        unit.slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        unit.slider.setRotaryParameters(juce::degreesToRadians(225.0f), juce::degreesToRadians(495.0f), true);
        unit.slider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        unit.slider.setPopupDisplayEnabled(true, true, this);
        unit.slider.setNumDecimalPlacesToDisplay(stepped ? 0 : 1);
        if (isDb)
            unit.slider.setTextValueSuffix(" dB");
        unit.slider.setMouseCursor(juce::MouseCursor::UpDownResizeCursor);
        unit.slider.getProperties().set("stepped", stepped);
        unit.slider.getProperties().set("isDb", isDb);
        unit.slider.getProperties().set("dbMin", dbMin);
        unit.slider.getProperties().set("dbMax", dbMax);
        unit.slider.getProperties().set("compact", isDb);
        addAndMakeVisible(unit.slider);

        unit.label.setText(name, juce::dontSendNotification);
        unit.label.setJustificationType(juce::Justification::centred);
        unit.label.setColour(juce::Label::textColourId, juce::Colour(0xffd5dde8));
        unit.label.setFont(LunaticCompat::makeFont(isDb ? 8.2f : 9.0f, true));
        addAndMakeVisible(unit.label);

        unit.attachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
            processor.apvts, paramId, unit.slider);
    }

    void refreshPowerDependentUI()
    {
        if (inputJacks)   inputJacks->repaint();
        if (shineSwitch)  shineSwitch->repaint();
        if (apolloSwitch) apolloSwitch->repaint();
        if (phaseSwitch)  phaseSwitch->repaint();
        if (cabSwitch)    cabSwitch->repaint();
        repaint();
    }

    LunaticToneMachineAudioProcessor& processor;
    LunaticRackLookAndFeel lnf;

    std::array<KnobUnit, 11> ampKnobs;
    KnobUnit                 inputTrimKnob;
    KnobUnit                 outVolKnob;

    std::unique_ptr<RightAngleInputJackSelector> inputJacks;
    std::unique_ptr<LunarToggleSwitch>           shineSwitch;
    std::unique_ptr<LunarToggleSwitch>           apolloSwitch;
    std::unique_ptr<LunarPhaseThreeWaySwitch>    phaseSwitch;
    std::unique_ptr<SkyBluePowerRocker>          powerRocker;
    std::unique_ptr<LunalatorCabSwitch>          cabSwitch;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LunaticToneMachineAudioProcessorEditor)
};

// =============================================================================
// 7. AUDIO PROCESSOR IMPLEMENTATION & PLUGIN ENTRY POINT
// =============================================================================
LunaticToneMachineAudioProcessor::LunaticToneMachineAudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "PARAMS", createParameterLayout())
{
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
    pCabOn      = apvts.getRawParameterValue("cabOn");
    pOutVol     = apvts.getRawParameterValue("outVol");
}

juce::AudioProcessorValueTreeState::ParameterLayout LunaticToneMachineAudioProcessor::createParameterLayout()
{
    using namespace LunaticCompat;
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("powerOn"),     "Power",         true));
    params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("fetOn"),       "FET Input",     false));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("fetGain"),    "FET Gain",      0.0f, 10.0f, 4.5f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("volume"),     "Volume",        0.0f, 10.0f, 5.5f));
    params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("shine"),       "Shine",         false));
    params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("apollo"),      "Apollo",        false));
    params.push_back(std::make_unique<juce::AudioParameterChoice>(makeParamID("mode"),      "Voicing",       juce::StringArray { "Full", "Half", "Crescent" }, 0));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("treble"),     "Treble",        0.0f, 10.0f, 5.5f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("middle"),     "Middle",        0.0f, 10.0f, 5.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("bass"),       "Bass",          0.0f, 10.0f, 5.5f));
    params.push_back(std::make_unique<juce::AudioParameterInt>(makeParamID("highFilter"),   "High Filter",   1, 11, 3));
    params.push_back(std::make_unique<juce::AudioParameterInt>(makeParamID("lowFilter"),    "Low Filter",    1, 11, 6));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("revSend"),    "Reverb Send",   0.0f, 10.0f, 3.5f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("revReturn"),  "Reverb Return", 0.0f, 10.0f, 2.5f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("master"),     "Master",        0.0f, 10.0f, 6.0f));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("presence"),   "Presence",      0.0f, 10.0f, 4.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("inputTrim"),  "Input Trim",    -12.0f,  12.0f,  0.0f));
    params.push_back(std::make_unique<juce::AudioParameterBool>(makeParamID("cabOn"),       "Cab Sim",        true));
    params.push_back(std::make_unique<juce::AudioParameterFloat>(makeParamID("outVol"),     "Output Volume", -24.0f,  12.0f,  0.0f));

    return { params.begin(), params.end() };
}

bool LunaticToneMachineAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto outSet = layouts.getMainOutputChannelSet();
    if (outSet != juce::AudioChannelSet::mono() && outSet != juce::AudioChannelSet::stereo())
        return false;
    const auto inSet = layouts.getMainInputChannelSet();
    return inSet == juce::AudioChannelSet::mono() || inSet == juce::AudioChannelSet::stereo();
}

void LunaticToneMachineAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    preparedMaxBlock = std::max(64, samplesPerBlock);
    oversampler.initProcessing(static_cast<size_t>(preparedMaxBlock));
    oversampler.reset();

    const double osRate = sampleRate * static_cast<double>(oversampler.getOversamplingFactor());
    ampCore.prepare(osRate);
    reverb.prepare(sampleRate);
    cabSim.prepare(sampleRate);

    inputTrimGain.reset(sampleRate, 0.015);
    outVolGain.reset(sampleRate, 0.015);
    cabMixSmooth.reset(sampleRate, 0.015);
    powerSmooth.reset(sampleRate, 0.020);

    inputTrimGain.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(pInputTrim->load()) * LunaticDSP::kInputRefCalibGain);
    outVolGain.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(pOutVol->load()));
    cabMixSmooth.setCurrentAndTargetValue(pCabOn->load() > 0.5f ? 1.0f : 0.0f);
    powerSmooth.setCurrentAndTargetValue(pPowerOn->load() > 0.5f ? 1.0f : 0.0f);
    reverb.setControls(pRevSend->load() * 0.1f, pRevReturn->load() * 0.1f, true);

    monoWorkBuffer.setSize(1, preparedMaxBlock);
    setLatencySamples(static_cast<int>(oversampler.getLatencyInSamples()));
}

void LunaticToneMachineAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int totalSamples = buffer.getNumSamples();
    const int numInCh      = getTotalNumInputChannels();
    const int numOutCh     = getTotalNumOutputChannels();

    if (totalSamples == 0 || numOutCh == 0)
        return;

    inputTrimGain.setTargetValue(juce::Decibels::decibelsToGain(pInputTrim->load()) * LunaticDSP::kInputRefCalibGain);
    outVolGain.setTargetValue(juce::Decibels::decibelsToGain(pOutVol->load()));
    cabMixSmooth.setTargetValue(pCabOn->load() > 0.5f ? 1.0f : 0.0f);
    powerSmooth.setTargetValue(pPowerOn->load() > 0.5f ? 1.0f : 0.0f);
    reverb.setControls(pRevSend->load() * 0.1f, pRevReturn->load() * 0.1f, false);

    LunaticDSP::AmpParams p;
    p.fetOn      = pFetOn->load() > 0.5f;
    p.fetGain    = pFetGain->load();
    p.volume     = pVolume->load();
    p.shine      = pShine->load() > 0.5f;
    p.apollo     = pApollo->load() > 0.5f;
    p.mode       = static_cast<int>(pMode->load());
    p.treble     = pTreble->load();
    p.middle     = pMiddle->load();
    p.bass       = pBass->load();
    p.highFilter = static_cast<int>(pHighFilter->load());
    p.lowFilter  = static_cast<int>(pLowFilter->load());
    p.master     = pMaster->load();
    p.presence   = pPresence->load();
    ampCore.updateParameters(p);

    int offset = 0;
    while (offset < totalSamples)
    {
        const int chunk = std::min(preparedMaxBlock, totalSamples - offset);
        float* monoPtr = monoWorkBuffer.getWritePointer(0);

        if (numInCh >= 2)
        {
            const float* inL = buffer.getReadPointer(0, offset);
            const float* inR = buffer.getReadPointer(1, offset);
            for (int i = 0; i < chunk; ++i)
                monoPtr[i] = 0.5f * (inL[i] + inR[i]) * inputTrimGain.getNextValue();
        }
        else if (numInCh == 1)
        {
            const float* in0 = buffer.getReadPointer(0, offset);
            for (int i = 0; i < chunk; ++i)
                monoPtr[i] = in0[i] * inputTrimGain.getNextValue();
        }
        else
        {
            std::fill(monoPtr, monoPtr + chunk, 0.0f);
        }

        juce::dsp::AudioBlock<float> monoBlock(monoWorkBuffer.getArrayOfWritePointers(), 1, static_cast<size_t>(chunk));
        auto osBlock = oversampler.processSamplesUp(monoBlock);
        float* osPtr = osBlock.getChannelPointer(0);
        const size_t osSamples = osBlock.getNumSamples();

        for (size_t i = 0; i < osSamples; ++i)
            osPtr[i] = ampCore.processSample(osPtr[i]);

        oversampler.processSamplesDown(monoBlock);

        for (int i = 0; i < chunk; ++i)
        {
            const float postRev = reverb.process(monoPtr[i]);
            const float cabOut  = cabSim.process(postRev);
            const float cabMix  = cabMixSmooth.getNextValue();
            const float blended = postRev * (1.0f - cabMix) + cabOut * cabMix;
            const float scaled  = blended * outVolGain.getNextValue();
            const float gated   = scaled * powerSmooth.getNextValue();
            monoPtr[i] = LunaticDSP::transparentCeiling(gated);
        }

        for (int ch = 0; ch < numOutCh; ++ch)
            buffer.copyFrom(ch, offset, monoPtr, chunk);

        offset += chunk;
    }
}

void LunaticToneMachineAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    try
    {
        if (auto xml = apvts.copyState().createXml())
            copyXmlToBinary(*xml, destData);
    }
    catch (...) {}
}

void LunaticToneMachineAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    try
    {
        if (auto xml = getXmlFromBinary(data, sizeInBytes))
            if (xml->hasTagName(apvts.state.getType()))
                apvts.replaceState(juce::ValueTree::fromXml(*xml));
    }
    catch (...) {}
}

juce::AudioProcessorEditor* LunaticToneMachineAudioProcessor::createEditor()
{
    return new LunaticToneMachineAudioProcessorEditor(*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new LunaticToneMachineAudioProcessor();
}