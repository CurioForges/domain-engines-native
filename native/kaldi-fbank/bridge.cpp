#include "bridge.h"
#include "kaldi-native-fbank/csrc/online-feature.h"
#include <algorithm>
#include <limits>
#include <memory>

// Native feature extraction is performed by the pinned Kaldi-compatible library.
// No inference, audio classification, thresholding or custom FFT is implemented here.
int32_t atelier_fbank_extract(const float *samples, size_t count, atelier_fbank_result *result) {
    if (!result) return 1;
    *result = {};
    if (!samples || count == 0 || count > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return 1;
    try {
        knf::FbankOptions opts;
        opts.frame_opts.samp_freq = 16000.0f;
        opts.frame_opts.frame_length_ms = 25.0f;
        opts.frame_opts.frame_shift_ms = 10.0f;
        opts.frame_opts.dither = 0.0f;
        opts.frame_opts.snip_edges = true;
        opts.mel_opts.num_bins = 128;
        opts.mel_opts.low_freq = 20.0f;
        opts.mel_opts.high_freq = 0.0f;
        opts.energy_floor = 1.0f;
        opts.use_energy = false;
        knf::OnlineFbank fbank(opts);
        fbank.AcceptWaveform(16000.0f, samples, static_cast<int32_t>(count));
        fbank.InputFinished();
        const int32_t frames = fbank.NumFramesReady();
        const int32_t bins = fbank.Dim();
        if (frames <= 0 || bins != 128) return 2;
        const auto n = static_cast<size_t>(frames) * static_cast<size_t>(bins);
        auto data = std::make_unique<float[]>(n);
        for (int32_t frame = 0; frame < frames; ++frame) {
            std::copy_n(fbank.GetFrame(frame), bins, data.get() + static_cast<size_t>(frame) * bins);
        }
        *result = {data.release(), static_cast<size_t>(frames), static_cast<size_t>(bins)};
        return 0;
    } catch (...) {
        return 2;
    }
}

void atelier_fbank_release(atelier_fbank_result *result) {
    if (result) { delete[] result->data; *result = {}; }
}
