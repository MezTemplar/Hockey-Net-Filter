// ndi_test send <raw_bgra_file> <ndi name> [fps]   -- loops 1920x1080 BGRA frames as an NDI source
// ndi_test pipe <ndi name> [fps] [uyvy]   -- reads raw 1920x1080 BGRA frames from stdin (e.g. from ffmpeg) and sends them as an NDI source
// ndi_test grab <source substring> <out.raw> <count>   -- saves N BGRA frames from an NDI source
#include <Processing.NDI.Lib.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <io.h>
#include <fcntl.h>
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const int W = 1920, H = 1080; const size_t FS = (size_t)W * H * 4;
    NDIlib_initialize(); std::string mode = argv[1];
    if (mode == "pipe") {
        _setmode(_fileno(stdin), _O_BINARY); double fps = argc > 3 ? atof(argv[3]) : 60; bool uy = argc > 4 && !strcmp(argv[4], "uyvy"); const size_t PS = uy ? (size_t)W * H * 2 : FS;
        NDIlib_send_create_t sc; sc.p_ndi_name = argv[2]; sc.clock_video = true; auto s = NDIlib_send_create(&sc);
        std::vector<uint8_t> buf(PS); printf("streaming stdin as NDI '%s' at %.0f fps\n", argv[2], fps);
        while (fread(buf.data(), 1, PS, stdin) == PS) {
            NDIlib_video_frame_v2_t v; v.xres = W; v.yres = H; v.FourCC = uy ? NDIlib_FourCC_video_type_UYVY : NDIlib_FourCC_video_type_BGRA; v.frame_rate_N = (int)(fps * 1000); v.frame_rate_D = 1000;
            v.picture_aspect_ratio = 16.f / 9; v.frame_format_type = NDIlib_frame_format_type_progressive; v.line_stride_in_bytes = W * (uy ? 2 : 4); v.p_data = buf.data();
            NDIlib_send_send_video_v2(s, &v);
        }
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
