// ndi_test send <raw_bgra_file> <ndi name> [fps]   -- loops 1920x1080 BGRA frames as an NDI source
// ndi_test pipe <ndi name> [fps] [uyvy] [--timestamp] [--start <seconds>] [--label <text>]
//     -- reads raw 1920x1080 frames from stdin (e.g. from ffmpeg) and sends them as an NDI source.
//        --timestamp burns a small yellow top-centre "label  HH:MM:SS:FF" counter into every frame
//        (FF = frame within the second); --start is the video position of the first frame in seconds.
//        --audio <pipe name> creates the Windows named pipe \\.\pipe\<pipe name>, which ffmpeg can write raw interleaved
//        f32le audio to (default 48000 Hz, 2 ch; override with --audio-rate / --audio-channels). It is sent as NDI audio.
//        Options must come after the positional arguments.
// ndi_test grab <source substring> <out.raw> <count>   -- saves N BGRA frames from an NDI source
#include <Processing.NDI.Lib.h>
#include <windows.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <io.h>
#include <fcntl.h>

struct TextMask { int w = 0, h = 0; std::vector<uint8_t> a; };

// Renders text with GDI (anti-aliased, white on black) and returns the coverage mask.
static TextMask renderText(const std::string& s, int px) {
    HDC dc = CreateCompatibleDC(nullptr);
    HFONT f = CreateFontA(-px, 0, 0, 0, FW_BOLD, 0, 0, 0, ANSI_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");
    HGDIOBJ of = SelectObject(dc, f);
    SIZE sz; GetTextExtentPoint32A(dc, s.c_str(), (int)s.size(), &sz);
    const int pad = 6; TextMask m; m.w = sz.cx + 1 + 2 * pad; m.h = sz.cy + 2 * pad;
    BITMAPINFO bi = {}; bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER); bi.bmiHeader.biWidth = m.w; bi.bmiHeader.biHeight = -m.h; bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr; HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ ob = SelectObject(dc, bmp);
    memset(bits, 0, (size_t)m.w * m.h * 4);
    SetBkMode(dc, TRANSPARENT); SetTextColor(dc, RGB(255, 255, 255)); TextOutA(dc, pad, pad, s.c_str(), (int)s.size()); TextOutA(dc, pad + 1, pad, s.c_str(), (int)s.size());
    m.a.resize((size_t)m.w * m.h);
    for (size_t i = 0; i < m.a.size(); i++) m.a[i] = ((uint8_t*)bits)[i * 4 + 1];
    SelectObject(dc, ob); SelectObject(dc, of); DeleteObject(bmp); DeleteObject(f); DeleteDC(dc);
    return m;
}

// Composites the mask (yellow text on a 55% black box) at the top centre of a W x H frame.
static void burnText(uint8_t* frame, int W, bool uyvy, const TextMask& m) {
    const float bg = 0.9f; const int x0 = ((W - m.w) / 2) & ~1, y0 = 10;
    for (int y = 0; y < m.h; y++) {
        for (int x = 0; x < m.w; x += 2) {
            float t0 = m.a[(size_t)y * m.w + x] / 255.f, t1 = (x + 1 < m.w ? m.a[(size_t)y * m.w + x + 1] : 0) / 255.f;
            if (uyvy) {
                uint8_t* p = frame + ((size_t)(y0 + y) * W + x0 + x) * 2;  // U Y0 V Y1
                float ta = 0.5f * (t0 + t1), U = p[0], V = p[2], Y0 = p[1], Y1 = p[3];
                Y0 = (Y0 * (1 - bg) + 16 * bg) * (1 - t0) + 219 * t0; Y1 = (Y1 * (1 - bg) + 16 * bg) * (1 - t1) + 219 * t1;
                U = (U * (1 - bg) + 128 * bg) * (1 - ta) + 16 * ta; V = (V * (1 - bg) + 128 * bg) * (1 - ta) + 138 * ta;
                p[0] = (uint8_t)(U + 0.5f); p[1] = (uint8_t)(Y0 + 0.5f); p[2] = (uint8_t)(V + 0.5f); p[3] = (uint8_t)(Y1 + 0.5f);
            } else {
                for (int k = 0; k < 2 && x + k < m.w; k++) {
                    uint8_t* p = frame + ((size_t)(y0 + y) * W + x0 + x + k) * 4; float t = k ? t1 : t0;  // B G R A
                    p[0] = (uint8_t)(p[0] * (1 - bg) * (1 - t) + 0.5f); p[1] = (uint8_t)((p[1] * (1 - bg)) * (1 - t) + 255 * t + 0.5f); p[2] = (uint8_t)((p[2] * (1 - bg)) * (1 - t) + 255 * t + 0.5f);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const int W = 1920, H = 1080; const size_t FS = (size_t)W * H * 4;
    NDIlib_initialize(); std::string mode = argv[1];
    if (mode == "pipe") {
        _setmode(_fileno(stdin), _O_BINARY); double fps = argc > 3 ? atof(argv[3]) : 60; bool uy = argc > 4 && !strcmp(argv[4], "uyvy"); const size_t PS = uy ? (size_t)W * H * 2 : FS;
        bool ts = false; double start = 0; std::string label, audioPipe; int aRate = 48000, aCh = 2;
        for (int i = 3; i < argc; i++) { std::string a = argv[i]; if (a == "--timestamp") ts = true; else if (a == "--start" && i + 1 < argc) start = atof(argv[++i]); else if (a == "--label" && i + 1 < argc) label = argv[++i];
            else if (a == "--audio" && i + 1 < argc) audioPipe = argv[++i]; else if (a == "--audio-rate" && i + 1 < argc) aRate = atoi(argv[++i]); else if (a == "--audio-channels" && i + 1 < argc) aCh = atoi(argv[++i]); }
        HANDLE ap = INVALID_HANDLE_VALUE;
        if (!audioPipe.empty()) {
            ap = CreateNamedPipeA(("\\\\.\\pipe\\" + audioPipe).c_str(), PIPE_ACCESS_INBOUND, PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT, 1, 0, 1 << 20, 0, nullptr);
            if (ap == INVALID_HANDLE_VALUE || aRate <= 0 || aCh <= 0) { fprintf(stderr, "cannot create audio pipe '%s' (error %lu)\n", audioPipe.c_str(), GetLastError()); return 1; }
        }
        NDIlib_send_create_t sc; sc.p_ndi_name = argv[2]; sc.clock_video = true; sc.clock_audio = ap != INVALID_HANDLE_VALUE; auto s = NDIlib_send_create(&sc);
        std::thread audioThread;
        if (ap != INVALID_HANDLE_VALUE) audioThread = std::thread([&] {  // raw interleaved f32le from the pipe -> planar NDI audio, 20 ms chunks
            if (!ConnectNamedPipe(ap, nullptr) && GetLastError() != ERROR_PIPE_CONNECTED) return;
            const int N = aRate / 50; std::vector<float> in((size_t)N * aCh), planar((size_t)N * aCh);
            for (;;) {
                size_t want = in.size() * sizeof(float), got = 0;
                while (got < want) { DWORD n = 0; if (!ReadFile(ap, (char*)in.data() + got, (DWORD)(want - got), &n, nullptr) || !n) return; got += n; }
                for (int i = 0; i < N; i++) for (int c = 0; c < aCh; c++) planar[(size_t)c * N + i] = in[(size_t)i * aCh + c];
                NDIlib_audio_frame_v3_t a; a.sample_rate = aRate; a.no_channels = aCh; a.no_samples = N; a.FourCC = NDIlib_FourCC_audio_type_FLTP; a.p_data = (uint8_t*)planar.data(); a.channel_stride_in_bytes = N * (int)sizeof(float);
                NDIlib_send_send_audio_v3(s, &a);
            }
        });
        std::vector<uint8_t> buf(PS); printf("streaming stdin as NDI '%s' at %.0f fps%s\n", argv[2], fps, ts ? " with timestamp overlay" : "");
        const long long fpsI = (long long)llround(fps), startFrames = (long long)llround(start * fps);
        long long idx = 0; std::string lastTxt; TextMask mask;
        auto fpsT0 = std::chrono::steady_clock::now(); long fpsN = 0;
        while (fread(buf.data(), 1, PS, stdin) == PS) {
            if (++fpsN >= 30) {
                auto now = std::chrono::steady_clock::now(); double el = std::chrono::duration<double>(now - fpsT0).count();
                if (el >= 1.0) { fprintf(stderr, "\r%.1f fps sent   ", fpsN / el); fpsT0 = now; fpsN = 0; }
            }
            if (ts) {
                long long tot = startFrames + idx++, sec = tot / fpsI; char t[64];
                snprintf(t, sizeof t, "%02lld:%02lld:%02lld:%02lld", sec / 3600, (sec / 60) % 60, sec % 60, tot % fpsI);
                std::string txt = label.empty() ? std::string(t) : label + "  " + t;
                if (txt != lastTxt) { mask = renderText(txt, 26); lastTxt = txt; }
                burnText(buf.data(), W, uy, mask);
            }
            NDIlib_video_frame_v2_t v; v.xres = W; v.yres = H; v.FourCC = uy ? NDIlib_FourCC_video_type_UYVY : NDIlib_FourCC_video_type_BGRA; v.frame_rate_N = (int)(fps * 1000); v.frame_rate_D = 1000;
            v.picture_aspect_ratio = 16.f / 9; v.frame_format_type = NDIlib_frame_format_type_progressive; v.line_stride_in_bytes = W * (uy ? 2 : 4); v.p_data = buf.data();
            NDIlib_send_send_video_v2(s, &v);
        }
        if (audioThread.joinable()) { CancelSynchronousIo(audioThread.native_handle()); audioThread.join(); CloseHandle(ap); }
        NDIlib_send_destroy(s); return 0;
    }
    if (mode == "send") {
        std::ifstream f(argv[2], std::ios::binary | std::ios::ate); size_t sz = (size_t)f.tellg(); f.seekg(0);
        std::vector<char> data(sz); f.read(data.data(), sz); size_t nf = sz / FS; double fps = argc > 4 ? atof(argv[4]) : 60;
        NDIlib_send_create_t sc; sc.p_ndi_name = argv[3]; sc.clock_video = true; auto s = NDIlib_send_create(&sc);
        printf("sending %zu frames loop at %.0f fps\n", nf, fps);
        for (size_t i = 0;; i++) {
            NDIlib_video_frame_v2_t v; v.xres = W; v.yres = H; v.FourCC = NDIlib_FourCC_video_type_BGRA; v.frame_rate_N = (int)(fps * 1000); v.frame_rate_D = 1000;
            v.picture_aspect_ratio = 16.f / 9; v.frame_format_type = NDIlib_frame_format_type_progressive; v.line_stride_in_bytes = W * 4; v.p_data = (uint8_t*)&data[(i % nf) * FS];
            NDIlib_send_send_video_v2(s, &v);
        }
    } else {
        auto fnd = NDIlib_find_create_v2(); NDIlib_recv_instance_t r = nullptr;
        while (!r) { NDIlib_find_wait_for_sources(fnd, 1000); uint32_t n; auto s = NDIlib_find_get_current_sources(fnd, &n);
            for (uint32_t i = 0; i < n; i++) if (strstr(s[i].p_ndi_name, argv[2])) { NDIlib_recv_create_v3_t rc; rc.source_to_connect_to = s[i]; rc.color_format = NDIlib_recv_color_format_BGRX_BGRA; r = NDIlib_recv_create_v3(&rc); break; } }
        int want = atoi(argv[4]), got = 0; std::ofstream o(argv[3], std::ios::binary); int skip = 120;
        auto t0 = std::chrono::steady_clock::now(); int cnt = 0;
        while (got < want) { NDIlib_video_frame_v2_t v; if (NDIlib_recv_capture_v3(r, &v, nullptr, nullptr, 1000) == NDIlib_frame_type_video) {
            cnt++; if (cnt > skip) { o.write((char*)v.p_data, (size_t)v.xres * v.yres * 4); got++; if (got == 1) printf("frame size %dx%d\n", v.xres, v.yres); } NDIlib_recv_free_video_v2(r, &v); } }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); printf("received %d frames in %.1fs (%.1f fps)\n", cnt, el, cnt / el);
    }
}
