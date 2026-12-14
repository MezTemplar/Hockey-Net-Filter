// NetFilter: NDI in -> CUDA preprocess (colour convert + optional resize) -> TensorRT -> CUDA postprocess -> NDI out
// Processing size comes from the engine: a 1920x1080 engine gives 1080p output, a 1280x720 engine gives 720p output
// (the 1080p input is resized on the GPU). NDI is exchanged as UYVY (BGRA/BGRX inputs are also accepted).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <NvInfer.h>
#include <Processing.NDI.Lib.h>
#include <conio.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

struct Logger : nvinfer1::ILogger {
    void log(Severity s, const char* m) noexcept override { if (s <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", m); }
} gLogger;

enum SrcFmt { FMT_UYVY = 0, FMT_BGRA = 1 };

__device__ inline float3 fetch(const unsigned char* src, int fmt, int sw, int sh, int x, int y) {
    x = min(max(x, 0), sw - 1); y = min(max(y, 0), sh - 1);
    if (fmt == FMT_BGRA) {
        uchar4 p = ((const uchar4*)src)[y * sw + x];
        return make_float3(p.z * (1.f / 255.f), p.y * (1.f / 255.f), p.x * (1.f / 255.f));
    }
    uchar4 q = ((const uchar4*)src)[y * (sw >> 1) + (x >> 1)];  // U Y0 V Y1
    float Y = ((x & 1) ? q.w : q.y), U = q.x - 128.f, V = q.z - 128.f;
    float yy = (Y - 16.f) * (1.f / 219.f);
    float r = yy + 1.5748f * V * (1.f / 224.f), g = yy - 0.1873f * U * (1.f / 224.f) - 0.4681f * V * (1.f / 224.f), b = yy + 1.8556f * U * (1.f / 224.f);
    return make_float3(fminf(fmaxf(r, 0.f), 1.f), fminf(fmaxf(g, 0.f), 1.f), fminf(fmaxf(b, 0.f), 1.f));
}

// bilinear sample of the source at the position corresponding to destination pixel (x, y)
__global__ void to_planar(const unsigned char* src, int fmt, int sw, int sh, __half* dst, int dw, int dh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    float3 c;
    if (sw == dw && sh == dh) c = fetch(src, fmt, sw, sh, x, y);
    else {
        float fx = (x + 0.5f) * sw / dw - 0.5f, fy = (y + 0.5f) * sh / dh - 0.5f;
        int x0 = (int)floorf(fx), y0 = (int)floorf(fy); float ax = fx - x0, ay = fy - y0;
        float3 a = fetch(src, fmt, sw, sh, x0, y0), b = fetch(src, fmt, sw, sh, x0 + 1, y0), d = fetch(src, fmt, sw, sh, x0, y0 + 1), e = fetch(src, fmt, sw, sh, x0 + 1, y0 + 1);
        c = make_float3((a.x * (1 - ax) + b.x * ax) * (1 - ay) + (d.x * (1 - ax) + e.x * ax) * ay,
                        (a.y * (1 - ax) + b.y * ax) * (1 - ay) + (d.y * (1 - ax) + e.y * ax) * ay,
                        (a.z * (1 - ax) + b.z * ax) * (1 - ay) + (d.z * (1 - ax) + e.z * ax) * ay);
    }
    int n = dw * dh, i = y * dw + x;
    dst[i] = __float2half(c.x); dst[n + i] = __float2half(c.y); dst[2 * n + i] = __float2half(c.z);
}

// one thread per pixel pair -> UYVY (BT.709, limited range)
__global__ void planar_to_uyvy(const __half* modelOut, const __half* orig, int keepRows, uchar4* dst, int w, int h) {
    int px = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= (w >> 1) || y >= h) return;
    const __half* src = (y < keepRows) ? orig : modelOut;
    int n = w * h, i0 = y * w + 2 * px;
    float Y[2], U = 0.f, V = 0.f;
    for (int k = 0; k < 2; k++) {
        float r = fminf(fmaxf(__half2float(src[i0 + k]), 0.f), 1.f), g = fminf(fmaxf(__half2float(src[n + i0 + k]), 0.f), 1.f), b = fminf(fmaxf(__half2float(src[2 * n + i0 + k]), 0.f), 1.f);
        Y[k] = 16.f + 219.f * (0.2126f * r + 0.7152f * g + 0.0722f * b);
        U += (-0.1146f * r - 0.3854f * g + 0.5f * b) * 0.5f;
        V += (0.5f * r - 0.4542f * g - 0.0458f * b) * 0.5f;
    }
    auto q = [](float v) { return (unsigned char)fminf(fmaxf(v + 0.5f, 0.f), 255.f); };
    dst[y * (w >> 1) + px] = make_uchar4(q(128.f + 224.f * U), q(Y[0]), q(128.f + 224.f * V), q(Y[1]));
}

static std::vector<char> readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", p.c_str()); exit(1); }
    std::vector<char> b((size_t)f.tellg()); f.seekg(0); f.read(b.data(), b.size()); return b;
}

int main(int argc, char** argv) {
    std::vector<std::string> pos; std::string late = "drop"; int keepTop = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--late" && i + 1 < argc) late = argv[++i]; else if (a == "--keep-top" && i + 1 < argc) keepTop = atoi(argv[++i]); else pos.push_back(a);
    }
    if (pos.size() < 3 || (late != "drop" && late != "pass" && late != "none")) {
        printf("usage: netfilter <engine> <input NDI source substring> <output NDI name> [--late drop|pass|none] [--keep-top <rows>]\n"
               "  --late drop  (default) if a frame took longer than the frame interval, discard the next input frame\n"
               "  --late pass  ...send the next frame unprocessed instead (net visible for that frame)\n"
               "  --late none  never skip\n"
               "  --keep-top N copy the top N rows (of a 1080-line frame) through unfiltered, e.g. to protect a burned-in timestamp\n");
        return 1;
    }
    const std::string enginePath = pos[0], wanted = pos[1], outName = pos[2];

    auto blob = readFile(enginePath);
    auto* runtime = nvinfer1::createInferRuntime(gLogger);
    auto* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine) { fprintf(stderr, "Engine load failed (rebuild it with trtexec on this machine)\n"); return 1; }
    auto* ctx = engine->createExecutionContext();
    const char* inName = engine->getIOTensorName(0);
    const char* outTName = engine->getIOTensorName(1);
    if (engine->getTensorDataType(inName) != nvinfer1::DataType::kHALF) { fprintf(stderr, "Engine IO must be FP16\n"); return 1; }
    auto dims = engine->getTensorShape(inName);
    const int PH = (int)dims.d[2], PW = (int)dims.d[3], PN = PW * PH;
    printf("Engine processes %dx%d\n", PW, PH);
    const int keepRows = keepTop * PH / 1080;

    CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    __half *dIn, *dOut; uchar4* dUyvyOut; unsigned char* dSrc = nullptr; size_t dSrcCap = 0;
    CK(cudaMalloc(&dIn, sizeof(__half) * 3 * PN)); CK(cudaMalloc(&dOut, sizeof(__half) * 3 * PN)); CK(cudaMalloc(&dUyvyOut, 2 * PN));
    ctx->setTensorAddress(inName, dIn); ctx->setTensorAddress(outTName, dOut);
    uint8_t* hIn = nullptr; size_t hInCap = 0;
    const int NB = 3; uint8_t* hOut[NB]; for (auto& b : hOut) CK(cudaHostAlloc((void**)&b, 2 * PN, cudaHostAllocDefault));
    int ob = 0;

    if (!NDIlib_initialize()) { fprintf(stderr, "NDI init failed\n"); return 1; }
    NDIlib_find_instance_t find = NDIlib_find_create_v2();
    NDIlib_recv_instance_t recv = nullptr;
    printf("Looking for NDI source containing '%s'...\n", wanted.c_str());
    while (!recv) {
        NDIlib_find_wait_for_sources(find, 1000);
        uint32_t n = 0; const NDIlib_source_t* s = NDIlib_find_get_current_sources(find, &n);
        for (uint32_t i = 0; i < n; i++) {
            if (!strstr(s[i].p_ndi_name, wanted.c_str()) || strstr(s[i].p_ndi_name, outName.c_str())) continue;
            printf("Connecting to %s\n", s[i].p_ndi_name);
            NDIlib_recv_create_v3_t rc; rc.source_to_connect_to = s[i]; rc.color_format = NDIlib_recv_color_format_fastest;
            rc.bandwidth = NDIlib_recv_bandwidth_highest; rc.allow_video_fields = false;
            recv = NDIlib_recv_create_v3(&rc); break;
        }
    }
    NDIlib_send_create_t sc; sc.p_ndi_name = outName.c_str(); sc.clock_video = false;
    NDIlib_send_instance_t send = NDIlib_send_create(&sc);

    printf("Running. [b] toggle bypass  [q] quit\n");
    bool bypass = false, skipNext = false;
    long frames = 0, dropped = 0, stale = 0, arrived = 0; double msSum = 0, totSum = 0;
    auto t0 = std::chrono::steady_clock::now();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    while (true) {
        if (_kbhit()) { int c = _getch(); if (c == 'q') break; if (c == 'b') { bypass = !bypass; printf("\nbypass %s\n", bypass ? "ON" : "OFF"); } }
        NDIlib_video_frame_v2_t vf;
        if (NDIlib_recv_capture_v3(recv, &vf, nullptr, nullptr, 100) != NDIlib_frame_type_video) continue;
        for (;;) {  // keep only the newest queued frame
            NDIlib_video_frame_v2_t nf;
            if (NDIlib_recv_capture_v3(recv, &nf, nullptr, nullptr, 0) == NDIlib_frame_type_video) { NDIlib_recv_free_video_v2(recv, &vf); vf = nf; stale++; arrived++; } else break;
        }
        arrived++;
        const bool uyvy = vf.FourCC == NDIlib_FourCC_video_type_UYVY || vf.FourCC == NDIlib_FourCC_video_type_UYVA;
        const bool bgra = vf.FourCC == NDIlib_FourCC_video_type_BGRA || vf.FourCC == NDIlib_FourCC_video_type_BGRX;
        const int sw = vf.xres, sh = vf.yres, bpp = uyvy ? 2 : 4;
        const bool ok = (uyvy || bgra) && (sw % 2 == 0) && vf.line_stride_in_bytes == sw * bpp;
        if (!ok) {
            fprintf(stderr, "Unsupported frame format/size %dx%d fourcc=%x, passing through\n", sw, sh, (unsigned)vf.FourCC);
            NDIlib_send_send_video_v2(send, &vf); NDIlib_recv_free_video_v2(recv, &vf); continue;
        }
        if (bypass) { NDIlib_send_send_video_v2(send, &vf); NDIlib_recv_free_video_v2(recv, &vf); continue; }
        const double interval = vf.frame_rate_N ? (double)vf.frame_rate_D / vf.frame_rate_N : 1.0 / 60;
        if (skipNext) {
            skipNext = false;
            if (late == "drop") { dropped++; NDIlib_recv_free_video_v2(recv, &vf); continue; }
            if (late == "pass") { dropped++; NDIlib_send_send_video_v2(send, &vf); NDIlib_recv_free_video_v2(recv, &vf); continue; }
        }
        auto ts = std::chrono::steady_clock::now();
        const size_t bytes = (size_t)sw * sh * bpp;
        if (bytes > hInCap) { if (hIn) cudaFreeHost(hIn); if (dSrc) cudaFree(dSrc); CK(cudaHostAlloc((void**)&hIn, bytes, cudaHostAllocDefault)); CK(cudaMalloc(&dSrc, bytes)); hInCap = dSrcCap = bytes; }
        cudaEventRecord(e0, st);
        memcpy(hIn, vf.p_data, bytes);
        CK(cudaMemcpyAsync(dSrc, hIn, bytes, cudaMemcpyHostToDevice, st));
        dim3 blk(32, 8), grd((PW + 31) / 32, (PH + 7) / 8), grd2(((PW >> 1) + 31) / 32, (PH + 7) / 8);
        to_planar<<<grd, blk, 0, st>>>(dSrc, bgra ? FMT_BGRA : FMT_UYVY, sw, sh, dIn, PW, PH);
        if (!ctx->enqueueV3(st)) { fprintf(stderr, "enqueueV3 failed\n"); break; }
        planar_to_uyvy<<<grd2, blk, 0, st>>>(dOut, dIn, keepRows, dUyvyOut, PW, PH);
        uint8_t* out = hOut[ob]; ob = (ob + 1) % NB;
        CK(cudaMemcpyAsync(out, dUyvyOut, 2 * PN, cudaMemcpyDeviceToHost, st));
        cudaEventRecord(e1, st);
        CK(cudaEventSynchronize(e1));
        float ms; cudaEventElapsedTime(&ms, e0, e1); msSum += ms;
        if (getenv("NF_DUMP") && frames == 0) { FILE* f = fopen("dump_in.raw", "wb"); fwrite(hIn, 1, bytes, f); fclose(f); f = fopen("dump_out.raw", "wb"); fwrite(out, 1, 2 * PN, f); fclose(f); printf("dumped fourcc=%x %dx%d stride=%d\n", (unsigned)vf.FourCC, sw, sh, vf.line_stride_in_bytes); }
        NDIlib_video_frame_v2_t of = vf;
        of.FourCC = NDIlib_FourCC_video_type_UYVY; of.xres = PW; of.yres = PH; of.line_stride_in_bytes = PW * 2; of.p_data = out;
        NDIlib_send_send_video_async_v2(send, &of);  // buffer stays valid for NB-1 further frames
        NDIlib_recv_free_video_v2(recv, &vf);
        frames++;
        auto now = std::chrono::steady_clock::now();
        double proc = std::chrono::duration<double>(now - ts).count(); totSum += proc;
        if (late != "none" && proc > interval) skipNext = true;
        double el = std::chrono::duration<double>(now - t0).count();
        if (el >= 1.0) {
            printf("\r%.1f fps out (%.1f in) | GPU %.1f ms, total %.1f ms/frame | late-skipped %ld, stale-dropped %ld   ", frames / el, arrived / el, msSum / frames, 1000 * totSum / frames, dropped, stale);
            fflush(stdout); frames = 0; arrived = 0; msSum = 0; totSum = 0; t0 = now;
        }
    }
    NDIlib_send_send_video_async_v2(send, nullptr);
    NDIlib_send_destroy(send); NDIlib_recv_destroy(recv); NDIlib_find_destroy(find); NDIlib_destroy();
    delete ctx; delete engine; delete runtime;
    return 0;
}
