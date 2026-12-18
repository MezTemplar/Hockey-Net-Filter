#pragma once

#include <cstdint>
#include <memory>
#include <string>

enum class HdmiPix { NV12, YUY2 };

struct HdmiFrame {
    const uint8_t* data = nullptr;
    int w = 0, h = 0, stride = 0;
    HdmiPix pix = HdmiPix::NV12;
};

class HdmiCapture {
public:
    HdmiCapture();
    HdmiCapture(const HdmiCapture&) = delete;
    HdmiCapture& operator=(const HdmiCapture&) = delete;
    ~HdmiCapture();

    static void listDevices();
    bool open(const std::string& nameSubstr, const std::string& modeSpec);
    int width() const;
    int height() const;
    int fpsN() const;
    int fpsD() const;
    HdmiPix pix() const;
    bool acquire(HdmiFrame& f, int timeoutMs, long& overwritten);
    bool failed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
