// ... existing code ...
class Closed4x12DynamicCab
{
public:
    void prepare(double fs) noexcept
    {
        fs = std::max(8000.0, fs);
        hpf1.setHighPass(fs, 82.0, 0.541);
        hpf2.setHighPass(fs, 82.0, 1.307);
        cabThump.setPeak(fs, 108.0, 1.50, 0.8);
        boxMud.setPeak(fs, 235.0, 1.55, -3.2);
        driverMid.setPeak(fs, 780.0, 0.95, 1.8);
        baffleDip.setPeak(fs, 1580.0, 4.60, -4.2);
        micBite.setPeak(fs, 2450.0, 1.65, 2.0);
        coneEdgeDip.setPeak(fs, 3280.0, 4.00, -4.8);
        micPres.setPeak(fs, 4350.0, 1.85, 0.3);
        grilleFizz.setPeak(fs, 5100.0, 3.20, -6.5);
        lpf1.setLowPass(fs, 4800.0, 0.78);
        lpf2.setLowPass(fs, 5400.0, 0.707);

        bleedLPF.setOnePoleLP(fs, 2850.0);
// ... existing code ...
    inline float process(float x) noexcept
    {
        // Voice-coil thermal compression + monotonic LF cone saturation (wavefolding 방지)
        const float energy = x * x;
        const float tCoeff = (energy > thermalEnv) ? thermAtk : thermRel;
        thermalEnv = tCoeff * thermalEnv + (1.0f - tCoeff) * energy;
        const float thermalScale = 1.0f / (1.0f + std::min(0.16f, thermalEnv * 0.14f));
        const float coneIn = x * thermalScale;

        const float lf = coneLfLPF.process(coneIn);
        const float hf = coneIn - lf;
        constexpr float kConeDrive = 0.55f;
        const float lfSat = std::tanh(lf * kConeDrive) / kConeDrive;
        const float mechOut = lfSat + hf;

        // 안전한 단조 비대칭 콘 새츄레이션
        const float asymCone = mechOut + 0.015f * std::tanh(mechOut) * mechOut;
        x = std::tanh(asymCone * 0.45f) / 0.45f;

        x = hpf1.process(x);
// ... existing code ...
    void prepare(double oversampledRate) noexcept
    {
        fs = std::max(16000.0, oversampledRate);

        inputGridLPF.setOnePoleLP(fs, 14500.0);
        fetHPF.setOnePoleHP(fs, 85.0);
        fetDrainHPF.setOnePoleHP(fs, 30.0);

        // Interstage coupling caps: 저음 기음(82 Hz)은 살리면서 게인 시 뭉개지는 서브 저역 정리
        v1aStage.prepare(fs, 11800.0, 68.0);
        v1bStage.prepare(fs, 10800.0, 78.0);
        toneStack.prepare(fs);

        lnfbBandLPF.setOnePoleLP(fs, 7500.0);
        lnfbSmoothLPF.setHighShelf(fs, 6000.0, 0.707, -1.5);

        shimmerFilter.setHighShelf(fs, 4500.0, 0.707, 1.5); // 1M // 33pF fixed shimmer

        otFluxLPF.setOnePoleLP(fs, 72.0);
        otSubTightHPF.setOnePoleHP(fs, 55.0);
        ulResPeak.setPeak(fs, 95.0, 1.5, 1.0);
// ... existing code ...
            // 6550A Ultra-Linear (40% OT Screen Tap Local Feedback) Dual-Branch Push-Pull Stage
            // x^3 발산 항 제거 -> 고게인/고마스터에서도 안정적인 포화 곡선 유지
            constexpr float headroom = 1.75f;
            const float screenRail   = 1.0f - std::clamp(b2Sag * 0.045f, 0.0f, 0.085f);
            const float ulDrive      = pwrIn - ulScreenState * 0.11f;
            const float scaled       = (ulDrive * railPower * screenRail) / headroom;
            const float posHalf      = std::max(0.0f, scaled);
            const float negHalf      = std::max(0.0f, -scaled);
            const float posOut       = posHalf / std::sqrt(1.0f + posHalf * posHalf * 0.96f);
            const float negOut       = negHalf / std::sqrt(1.0f + negHalf * negHalf * 1.04f);
            const float pwrOut       = (posOut - negOut) * headroom * 0.72f;
            ulScreenState            = pwrOut * 0.40f;

            // Output Transformer Jiles-Atherton-Inspired Magnetic Hysteresis (unity-gain normalized LF)
// ... existing code ...