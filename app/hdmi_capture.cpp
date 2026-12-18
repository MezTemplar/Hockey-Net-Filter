#include "hdmi_capture.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {
constexpr DWORD kVideoStream = MF_SOURCE_READER_FIRST_VIDEO_STREAM;

struct MfInit {
    bool com = false, mf = false;
    ~MfInit() {
        if (mf) MFShutdown();
        if (com) CoUninitialize();
    }
    bool start() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(hr)) return false;
        com = true;
        hr = MFStartup(MF_VERSION);
        if (FAILED(hr)) return false;
        mf = true;
        return true;
    }
};

struct Mode {
    ComPtr<IMFMediaType> type;
    GUID subtype = GUID_NULL;
    int w = 0, h = 0, fpsN = 0, fpsD = 1;
};

struct OutputInfo {
    int w = 0, h = 0, stride = 0, fpsN = 0, fpsD = 1;
    HdmiPix pix = HdmiPix::NV12;
    size_t bytes = 0;
};

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring out((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
    out.resize((size_t)n - 1);
    return out;
}

std::wstring lower(std::wstring s) {
    std::transform(s.begin(), s.end(), s.begin(), [](wchar_t c) { return (wchar_t)towlower(c); });
    return s;
}

std::string friendlyName(IMFActivate* device) {
    WCHAR* raw = nullptr;
    UINT32 len = 0;
    if (FAILED(device->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &raw, &len))) return "Unknown HDMI device";
    int n = WideCharToMultiByte(CP_UTF8, 0, raw, (int)len, nullptr, 0, nullptr, nullptr);
    std::string name((size_t)std::max(n, 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, raw, (int)len, name.data(), n, nullptr, nullptr);
    CoTaskMemFree(raw);
    return name;
}

std::string subtypeName(const GUID& subtype) {
    if (subtype == MFVideoFormat_NV12) return "NV12";
    if (subtype == MFVideoFormat_YUY2) return "YUY2";
    if (subtype == MFVideoFormat_MJPG) return "MJPG";
    WCHAR guid[64];
    if (!StringFromGUID2(subtype, guid, (int)(sizeof(guid) / sizeof(guid[0])))) return "unknown";
    int n = WideCharToMultiByte(CP_UTF8, 0, guid, -1, nullptr, 0, nullptr, nullptr);
    std::string name((size_t)std::max(n, 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, guid, -1, name.data(), n, nullptr, nullptr);
    if (n > 0) name.resize((size_t)n - 1);
    return name;
}

std::vector<ComPtr<IMFActivate>> enumerateDevices() {
    std::vector<ComPtr<IMFActivate>> out;
    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(&attrs, 1)) ||
        FAILED(attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID))) return out;
    IMFActivate** devices = nullptr;
    UINT32 count = 0;
    if (FAILED(MFEnumDeviceSources(attrs.Get(), &devices, &count))) return out;
    out.reserve(count);
    for (UINT32 i = 0; i < count; ++i) {
        ComPtr<IMFActivate> device;
        device.Attach(devices[i]);
        out.push_back(std::move(device));
    }
    CoTaskMemFree(devices);
    return out;
}

bool createReader(IMFMediaSource* source, bool videoProcessing, ComPtr<IMFSourceReader>& reader) {
    ComPtr<IMFAttributes> attrs;
    if (videoProcessing) {
        if (FAILED(MFCreateAttributes(&attrs, 1)) || FAILED(attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE))) return false;
    }
    return SUCCEEDED(MFCreateSourceReaderFromMediaSource(source, attrs.Get(), &reader));
}

std::vector<Mode> nativeModes(IMFSourceReader* reader) {
    std::vector<Mode> modes;
    for (DWORD i = 0;; ++i) {
        ComPtr<IMFMediaType> type;
        HRESULT hr = reader->GetNativeMediaType(kVideoStream, i, &type);
        if (hr == MF_E_NO_MORE_TYPES) break;
        if (FAILED(hr)) break;
        Mode mode; mode.type = type;
        UINT32 w = 0, h = 0, fpsN = 0, fpsD = 0;
        if (FAILED(type->GetGUID(MF_MT_SUBTYPE, &mode.subtype)) ||
            FAILED(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &w, &h)) ||
            FAILED(MFGetAttributeRatio(type.Get(), MF_MT_FRAME_RATE, &fpsN, &fpsD)) || !fpsD) continue;
        mode.w = (int)w; mode.h = (int)h; mode.fpsN = (int)fpsN; mode.fpsD = (int)fpsD;
        modes.push_back(std::move(mode));
    }
    return modes;
}

void printModes(const std::string& name, const std::vector<Mode>& modes) {
    if (!name.empty()) printf("  %s\n", name.c_str());
    if (modes.empty()) { printf("    no native video modes\n"); return; }
    for (const auto& m : modes)
        printf("    %s %dx%d @ %.3f fps\n", subtypeName(m.subtype).c_str(), m.w, m.h, (double)m.fpsN / m.fpsD);
}

bool supported(const Mode& m) {
    return m.subtype == MFVideoFormat_NV12 || m.subtype == MFVideoFormat_YUY2 || m.subtype == MFVideoFormat_MJPG;
}

int formatPriority(const GUID& subtype) {
    if (subtype == MFVideoFormat_NV12) return 3;
    if (subtype == MFVideoFormat_YUY2) return 2;
    if (subtype == MFVideoFormat_MJPG) return 1;
    return 0;
}

bool parseMode(const std::string& spec, int& w, int& h, double& fps) {
    char extra = 0;
    if (sscanf_s(spec.c_str(), "%dx%d@%lf%c", &w, &h, &fps, &extra, 1) != 3) return false;
    return w > 0 && h > 0 && fps > 0;
}

bool describeOutput(IMFMediaType* type, OutputInfo& info) {
    GUID subtype;
    UINT32 w = 0, h = 0, fpsN = 0, fpsD = 0;
    if (FAILED(type->GetGUID(MF_MT_SUBTYPE, &subtype)) ||
        FAILED(MFGetAttributeSize(type, MF_MT_FRAME_SIZE, &w, &h)) ||
        FAILED(MFGetAttributeRatio(type, MF_MT_FRAME_RATE, &fpsN, &fpsD)) || !fpsD) return false;
    if (subtype == MFVideoFormat_NV12) info.pix = HdmiPix::NV12;
    else if (subtype == MFVideoFormat_YUY2) info.pix = HdmiPix::YUY2;
    else return false;
    UINT32 rawStride = 0;
    int stride = (int)w * (info.pix == HdmiPix::YUY2 ? 2 : 1);
    if (SUCCEEDED(type->GetUINT32(MF_MT_DEFAULT_STRIDE, &rawStride))) {
        LONG signedStride = (LONG)rawStride;
        stride = (int)(signedStride < 0 ? -signedStride : signedStride);
    }
    if (stride < (int)w * (info.pix == HdmiPix::YUY2 ? 2 : 1)) return false;
    info.w = (int)w; info.h = (int)h; info.stride = stride;
    info.fpsN = (int)fpsN; info.fpsD = (int)fpsD;
    info.bytes = (size_t)stride * h * (info.pix == HdmiPix::NV12 ? 3 : 2) / 2;
    return info.w > 0 && info.h > 0;
}

bool setOutputType(IMFSourceReader* reader, const Mode& mode) {
    if (mode.subtype != MFVideoFormat_MJPG)
        return SUCCEEDED(reader->SetCurrentMediaType(kVideoStream, nullptr, mode.type.Get()));
    ComPtr<IMFMediaType> output;
    if (FAILED(MFCreateMediaType(&output)) ||
        FAILED(output->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video)) ||
        FAILED(output->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12)) ||
        FAILED(MFSetAttributeSize(output.Get(), MF_MT_FRAME_SIZE, (UINT32)mode.w, (UINT32)mode.h)) ||
        FAILED(MFSetAttributeRatio(output.Get(), MF_MT_FRAME_RATE, (UINT32)mode.fpsN, (UINT32)mode.fpsD)) ||
        FAILED(output->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive))) return false;
    return SUCCEEDED(reader->SetCurrentMediaType(kVideoStream, nullptr, output.Get()));
}
}

struct HdmiCapture::Impl {
    MfInit init;
    ComPtr<IMFMediaSource> source;
    ComPtr<IMFSourceReader> reader;
    std::thread thread;
    std::atomic<bool> stop{false};
    mutable std::mutex mutex;
    std::condition_variable cv;
    std::vector<uint8_t> work, latest, consumer;
    bool fresh = false, captureFailed = false;
    long overwrittenCount = 0;
    int w = 0, h = 0, stride = 0, rateN = 0, rateD = 1;
    HdmiPix format = HdmiPix::NV12;

    ~Impl() { stopCapture(); }

    void markFailed() {
        std::lock_guard<std::mutex> lock(mutex);
        captureFailed = true;
        cv.notify_all();
    }

    void stopCapture() {
        stop = true;
        if (reader && thread.joinable()) reader->Flush(kVideoStream);
        if (thread.joinable()) thread.join();
        reader.Reset();
        if (source) { source->Shutdown(); source.Reset(); }
        if (init.mf) { MFShutdown(); init.mf = false; }
        if (init.com) { CoUninitialize(); init.com = false; }
    }

    bool refreshType() {
        ComPtr<IMFMediaType> type;
        OutputInfo info;
        if (FAILED(reader->GetCurrentMediaType(kVideoStream, &type)) || !describeOutput(type.Get(), info)) return false;
        std::lock_guard<std::mutex> lock(mutex);
        w = info.w; h = info.h; stride = info.stride; rateN = info.fpsN; rateD = info.fpsD; format = info.pix;
        work.resize(info.bytes); latest.resize(info.bytes); consumer.resize(info.bytes);
        fresh = false;
        return true;
    }

    void run() {
        HRESULT comHr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(comHr)) { markFailed(); return; }
        while (!stop) {
            DWORD stream = 0, flags = 0;
            LONGLONG timestamp = 0;
            ComPtr<IMFSample> sample;
            HRESULT hr = reader->ReadSample(kVideoStream, 0, &stream, &flags, &timestamp, &sample);
            if (FAILED(hr) || (flags & MF_SOURCE_READERF_ERROR)) { markFailed(); break; }
            if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
                if (!refreshType()) { markFailed(); break; }
            }
            if (!sample) continue;
            ComPtr<IMFMediaBuffer> buffer;
            if (FAILED(sample->ConvertToContiguousBuffer(&buffer))) { markFailed(); break; }
            BYTE* data = nullptr;
            DWORD maxLen = 0, len = 0;
            if (FAILED(buffer->Lock(&data, &maxLen, &len))) { markFailed(); break; }
            size_t need = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                need = work.size();
            }
            if (len < need) {
                buffer->Unlock();
                markFailed();
                break;
            }
            memcpy(work.data(), data, need);
            buffer->Unlock();
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (fresh) ++overwrittenCount;
                work.swap(latest);
                fresh = true;
            }
            cv.notify_one();
        }
        CoUninitialize();
    }
};

HdmiCapture::HdmiCapture() : p(new Impl) {}
HdmiCapture::~HdmiCapture() = default;

void HdmiCapture::listDevices() {
    MfInit init;
    if (!init.start()) { fprintf(stderr, "Media Foundation initialization failed\n"); return; }
    auto devices = enumerateDevices();
    if (devices.empty()) { printf("No HDMI capture devices found\n"); return; }
    for (size_t i = 0; i < devices.size(); ++i) {
        const std::string name = friendlyName(devices[i].Get());
        ComPtr<IMFMediaSource> source;
        ComPtr<IMFSourceReader> reader;
        std::vector<Mode> modes;
        if (SUCCEEDED(devices[i]->ActivateObject(IID_PPV_ARGS(&source))) && createReader(source.Get(), false, reader))
            modes = nativeModes(reader.Get());
        printf("[%zu] %s\n", i, name.c_str());
        if (reader) printModes("", modes);
        else printf("    unable to open device\n");
        reader.Reset();
        if (source) source->Shutdown();
    }
}

bool HdmiCapture::open(const std::string& nameSubstr, const std::string& modeSpec) {
    if (!p->init.start()) { fprintf(stderr, "Media Foundation initialization failed\n"); return false; }
    int wantW = 0, wantH = 0;
    double wantFps = 0;
    if (!modeSpec.empty() && !parseMode(modeSpec, wantW, wantH, wantFps)) {
        fprintf(stderr, "Invalid HDMI mode '%s'; expected WxH@fps\n", modeSpec.c_str());
        return false;
    }
    const std::wstring wanted = lower(widen(nameSubstr));
    auto devices = enumerateDevices();
    bool matchedName = false, foundModes = false;
    std::string lastName;
    std::vector<Mode> lastModes;
    for (auto& device : devices) {
        const std::string name = friendlyName(device.Get());
        if (lower(widen(name)).find(wanted) == std::wstring::npos) continue;
        matchedName = true; lastName = name;
        ComPtr<IMFMediaSource> source;
        if (FAILED(device->ActivateObject(IID_PPV_ARGS(&source)))) continue;
        ComPtr<IMFSourceReader> baseReader;
        if (!createReader(source.Get(), false, baseReader)) { source->Shutdown(); continue; }
        auto modes = nativeModes(baseReader.Get());
        foundModes = true; lastModes = modes;
        std::vector<const Mode*> choices;
        for (const auto& mode : modes) {
            if (!supported(mode)) continue;
            if (!modeSpec.empty()) {
                const double fps = (double)mode.fpsN / mode.fpsD;
                if (mode.w != wantW || mode.h != wantH || fabs(fps - wantFps) > wantFps * 0.01) continue;
            }
            choices.push_back(&mode);
        }
        std::sort(choices.begin(), choices.end(), [](const Mode* a, const Mode* b) {
            const double afps = (double)a->fpsN / a->fpsD, bfps = (double)b->fpsN / b->fpsD;
            const bool afast = afps >= 50, bfast = bfps >= 50;
            if (afast != bfast) return afast;
            const long long ap = (long long)a->w * a->h, bp = (long long)b->w * b->h;
            if (ap != bp) return ap > bp;
            if (afps != bfps) return afps > bfps;
            return formatPriority(a->subtype) > formatPriority(b->subtype);
        });
        for (const Mode* mode : choices) {
            ComPtr<IMFSourceReader> reader;
            if (mode->subtype == MFVideoFormat_MJPG) {
                baseReader.Reset();
                if (!createReader(source.Get(), true, reader)) continue;
            } else {
                if (!baseReader && !createReader(source.Get(), false, baseReader)) continue;
                reader = baseReader;
            }
            if (!setOutputType(reader.Get(), *mode)) continue;
            ComPtr<IMFMediaType> current;
            OutputInfo info;
            if (FAILED(reader->GetCurrentMediaType(kVideoStream, &current)) || !describeOutput(current.Get(), info)) continue;
            p->w = info.w; p->h = info.h; p->stride = info.stride; p->rateN = info.fpsN; p->rateD = info.fpsD; p->format = info.pix;
            p->work.resize(info.bytes); p->latest.resize(info.bytes); p->consumer.resize(info.bytes);
            p->source = source; p->reader = reader;
            printf("HDMI capture: %s %dx%d @ %.3f fps %s\n", name.c_str(), info.w, info.h, (double)info.fpsN / info.fpsD, info.pix == HdmiPix::NV12 ? "NV12" : "YUY2");
            p->thread = std::thread([impl = p.get()] { impl->run(); });
            return true;
        }
        source->Shutdown();
    }
    if (!matchedName) fprintf(stderr, "No HDMI capture device matches '%s'\n", nameSubstr.c_str());
    else if (!foundModes) fprintf(stderr, "Could not open HDMI device matching '%s'\n", nameSubstr.c_str());
    else {
        fprintf(stderr, "No native HDMI mode matches '%s'; available modes for %s:\n", modeSpec.c_str(), lastName.c_str());
        printModes(lastName, lastModes);
    }
    return false;
}

int HdmiCapture::width() const { std::lock_guard<std::mutex> lock(p->mutex); return p->w; }
int HdmiCapture::height() const { std::lock_guard<std::mutex> lock(p->mutex); return p->h; }
int HdmiCapture::fpsN() const { std::lock_guard<std::mutex> lock(p->mutex); return p->rateN; }
int HdmiCapture::fpsD() const { std::lock_guard<std::mutex> lock(p->mutex); return p->rateD; }
HdmiPix HdmiCapture::pix() const { std::lock_guard<std::mutex> lock(p->mutex); return p->format; }

bool HdmiCapture::acquire(HdmiFrame& f, int timeoutMs, long& overwritten) {
    std::unique_lock<std::mutex> lock(p->mutex);
    if (!p->cv.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] { return p->fresh || p->captureFailed || p->stop; }) || !p->fresh) return false;
    p->consumer.swap(p->latest);
    p->fresh = false;
    overwritten = p->overwrittenCount;
    p->overwrittenCount = 0;
    f.data = p->consumer.data(); f.w = p->w; f.h = p->h; f.stride = p->stride; f.pix = p->format;
    return true;
}

bool HdmiCapture::failed() const {
    std::lock_guard<std::mutex> lock(p->mutex);
    return p->captureFailed;
}
