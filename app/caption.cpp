#include "caption.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

#include <algorithm>
#include <cstring>

std::vector<uint8_t> renderCaption(const std::string& text, int fontPx, int& w, int& h) {
    w = h = 0;
    if (text.empty() || fontPx <= 0) return {};
    HDC dc = CreateCompatibleDC(nullptr);
    if (!dc) return {};
    HFONT font = CreateFontA(-fontPx, 0, 0, 0, FW_BOLD, 0, 0, 0, ANSI_CHARSET, OUT_DEFAULT_PRECIS,
                             CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE, "Segoe UI");
    if (!font) { DeleteDC(dc); return {}; }
    HGDIOBJ oldFont = SelectObject(dc, font);
    SIZE textSize{};
    if (!GetTextExtentPoint32A(dc, text.c_str(), (int)text.size(), &textSize)) {
        SelectObject(dc, oldFont); DeleteObject(font); DeleteDC(dc); return {};
    }
    const int pad = std::max(fontPx / 3, 1);
    w = textSize.cx + 2 * pad; h = textSize.cy + 2 * pad;
    BITMAPINFO bi{}; bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER); bi.bmiHeader.biWidth = w; bi.bmiHeader.biHeight = -h;
    bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP bitmap = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!bitmap || !bits) {
        if (bitmap) DeleteObject(bitmap);
        SelectObject(dc, oldFont); DeleteObject(font); DeleteDC(dc); w = h = 0; return {};
    }
    HGDIOBJ oldBitmap = SelectObject(dc, bitmap);
    if (!oldBitmap || oldBitmap == HGDI_ERROR) {
        DeleteObject(bitmap); SelectObject(dc, oldFont); DeleteObject(font); DeleteDC(dc); w = h = 0; return {};
    }
    memset(bits, 0, (size_t)w * h * 4);
    SetBkMode(dc, TRANSPARENT); SetTextColor(dc, RGB(255, 255, 255));
    TextOutA(dc, pad, pad, text.c_str(), (int)text.size());
    GdiFlush();
    std::vector<uint8_t> mask((size_t)w * h);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = ((const uint8_t*)bits)[i * 4 + 1];
    SelectObject(dc, oldBitmap); SelectObject(dc, oldFont);
    DeleteObject(bitmap); DeleteObject(font); DeleteDC(dc);
    return mask;
}
