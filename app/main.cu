// NetFilter: NDI in -> CUDA preprocess -> TensorRT -> CUDA postprocess -> NDI out
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <NvInfer.h>
#include <Processing.NDI.Lib.h>
#include <conio.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

struct Logger : nvinfer1::ILogger {
    void log(Severity s, const char* m) noexcept override { if (s <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", m); }
} gLogger;

__global__ void bgra_to_planar(const uchar4* src, __half* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uchar4 p = src[i];
    const float k = 1.f / 255.f;
    dst[i] = __float2half(p.z * k);
    dst[n + i] = __float2half(p.y * k);
    dst[2 * n + i] = __float2half(p.x * k);
}

__global__ void planar_to_bgra(const __half* src, uchar4* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto cv = [](float v) { return (unsigned char)fminf(fmaxf(v * 255.f + 0.5f, 0.f), 255.f); };
    dst[i] = make_uchar4(cv(__half2float(src[2 * n + i])), cv(__half2float(src[n + i])), cv(__half2float(src[i])), 255);
}

static std::vector<char> readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", p.c_str()); exit(1); }
    std::vector<char> b((size_t)f.tellg()); f.seekg(0); f.read(b.data(), b.size()); return b;
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: netfilter <engine> <input NDI source substring> <output NDI name>\n"); return 1; }
    const std::string enginePath = argv[1], wanted = argv[2], outName = argv[3];
    const int W = 1920, H = 1080, N = W * H;

    // TensorRT
    auto blob = readFile(enginePath);
    auto* runtime = nvinfer1::createInferRuntime(gLogger);
    auto* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine) { fprintf(stderr, "Engine load failed (rebuild it with trtexec on this machine)\n"); return 1; }
    auto* ctx = engine->createExecutionContext();
    const char* inName = engine->getIOTensorName(0);
    const char* outTName = engine->getIOTensorName(1);
    if (engine->getTensorDataType(inName) != nvinfer1::DataType::kHALF) { fprintf(stderr, "Engine IO must be FP16\n"); return 1; }

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    __half *dIn, *dOut; uchar4 *dBgraIn, *dBgraOut;
    CK(cudaMalloc(&dIn, sizeof(__half) * 3 * N)); CK(cudaMalloc(&dOut, sizeof(__half) * 3 * N));
    CK(cudaMalloc(&dBgraIn, 4 * N)); CK(cudaMalloc(&dBgraOut, 4 * N));
    ctx->setTensorAddress(inName, dIn); ctx->setTensorAddress(outTName, dOut);
    uint8_t* hIn; CK(cudaHostAlloc((void**)&hIn, 4 * N, cudaHostAllocDefault));
    const int NB = 3; uint8_t* hOut[NB]; for (auto& b : hOut) CK(cudaHostAlloc((void**)&b, 4 * N, cudaHostAllocDefault));
    int ob = 0;

    // NDI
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
            NDIlib_recv_create_v3_t rc; rc.source_to_connect_to = s[i]; rc.color_format = NDIlib_recv_color_format_BGRX_BGRA;
            rc.bandwidth = NDIlib_recv_bandwidth_highest; rc.allow_video_fields = false;
            recv = NDIlib_recv_create_v3(&rc); break;
        }
    }
    NDIlib_send_create_t sc; sc.p_ndi_name = outName.c_str(); sc.clock_video = false;
    NDIlib_send_instance_t send = NDIlib_send_create(&sc);

    printf("Running. [b] toggle bypass  [q] quit\n");
    bool bypass = false; int frames = 0; double msSum = 0;
    auto t0 = std::chrono::steady_clock::now();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    while (true) {
        if (_kbhit()) { int c = _getch(); if (c == 'q') break; if (c == 'b') { bypass = !bypass; printf("\nbypass %s\n", bypass ? "ON" : "OFF"); } }
        NDIlib_video_frame_v2_t vf;
        if (NDIlib_recv_capture_v3(recv, &vf, nullptr, nullptr, 100) != NDIlib_frame_type_video) continue;
        // drop backlog: keep only the newest frame
        for (;;) {
            NDIlib_video_frame_v2_t nf;
            if (NDIlib_recv_capture_v3(recv, &nf, nullptr, nullptr, 0) == NDIlib_frame_type_video) { NDIlib_recv_free_video_v2(recv, &vf); vf = nf; } else break;
        }
        bool ok = vf.xres == W && vf.yres == H && (vf.FourCC == NDIlib_FourCC_video_type_BGRA || vf.FourCC == NDIlib_FourCC_video_type_BGRX) && vf.line_stride_in_bytes == W * 4;
        if (!ok || bypass) {
            if (!ok) fprintf(stderr, "Unsupported frame %dx%d, passing through\n", vf.xres, vf.yres);
            NDIlib_send_send_video_v2(send, &vf);  // synchronous: safe to free afterwards
            NDIlib_recv_free_video_v2(recv, &vf); continue;
        }
        cudaEventRecord(e0, st);
        memcpy(hIn, vf.p_data, 4 * N);
        CK(cudaMemcpyAsync(dBgraIn, hIn, 4 * N, cudaMemcpyHostToDevice, st));
        const int T = 256, B = (N + T - 1) / T;
        bgra_to_planar<<<B, T, 0, st>>>(dBgraIn, dIn, N);
        if (!ctx->enqueueV3(st)) { fprintf(stderr, "enqueueV3 failed\n"); break; }
        planar_to_bgra<<<B, T, 0, st>>>(dOut, dBgraOut, N);
        uint8_t* out = hOut[ob]; ob = (ob + 1) % NB;
        CK(cudaMemcpyAsync(out, dBgraOut, 4 * N, cudaMemcpyDeviceToHost, st));
        cudaEventRecord(e1, st);
        CK(cudaStreamSynchronize(st));
        float ms; cudaEventElapsedTime(&ms, e0, e1); msSum += ms;
        NDIlib_video_frame_v2_t of = vf; of.p_data = out;
        NDIlib_send_send_video_async_v2(send, &of);  // buffer stays valid for NB-1 further frames
        NDIlib_recv_free_video_v2(recv, &vf);
        frames++;
        auto now = std::chrono::steady_clock::now();
        double el = std::chrono::duration<double>(now - t0).count();
        if (el >= 1.0) { printf("\r%.1f fps, GPU+copy %.1f ms   ", frames / el, msSum / frames); fflush(stdout); frames = 0; msSum = 0; t0 = now; }
    }
    NDIlib_send_send_video_async_v2(send, nullptr);
    NDIlib_send_destroy(send); NDIlib_recv_destroy(recv); NDIlib_find_destroy(find); NDIlib_destroy();
    delete ctx; delete engine; delete runtime;
    return 0;
}
