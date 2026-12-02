// gpuemu — conversions demi-précision (IEEE fp16) et bfloat16
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace gpuemu::ptx {

inline float bits_to_float(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
inline uint32_t float_to_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

// fp32 -> fp16, arrondi au plus proche (pair) ; mode = 0 (rn), 1 (rz), 2 (rm), 3 (rp)
inline uint16_t float_to_half(float f, int mode = 0) {
  uint32_t x = float_to_bits(f);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t ax = x & 0x7fffffffu;
  if (ax >= 0x7f800000u) {  // Inf / NaN
    if (ax > 0x7f800000u) return (uint16_t)(sign | 0x7e00u);
    return (uint16_t)(sign | 0x7c00u);
  }
  bool neg = sign != 0;
  // Arrondi générique : on calcule via double pour la simplicité
  double a = (double)bits_to_float(ax);
  if (a >= 65520.0) {
    bool to_inf = (mode == 0) || (mode == 3 && !neg) || (mode == 2 && neg);
    if (a >= 65520.0 && mode == 0) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | (to_inf ? 0x7c00u : 0x7bffu));
  }
  // exposant
  int e;
  std::frexp(a, &e);  // a = m * 2^e, m dans [0.5,1)
  int exp_h = e - 1;  // exposant normalisé
  double scale;
  if (exp_h < -14) scale = std::ldexp(1.0, 24);           // sous-normal : unité = 2^-24
  else scale = std::ldexp(1.0, 10 - exp_h);               // normal : 10 bits de mantisse
  double v = a * scale;
  double r;
  switch (mode) {
    case 1: r = std::trunc(v); break;
    case 2: r = neg ? std::ceil(v) : std::floor(v); break;
    case 3: r = neg ? std::floor(v) : std::ceil(v); break;
    default: r = std::nearbyint(v); break;  // pair au plus proche (mode FE_TONEAREST)
  }
  uint32_t m = (uint32_t)r;
  uint32_t h;
  if (exp_h < -14) {
    h = m;  // peut atteindre 0x400 => devient normal, c'est correct
  } else {
    if (m >= 2048) {  // débordement de mantisse après arrondi
      m >>= 1;
      exp_h++;
    }
    if (exp_h > 15) return (uint16_t)(sign | 0x7c00u);
    h = ((uint32_t)(exp_h + 15) << 10) | (m & 0x3ffu);
  }
  return (uint16_t)(sign | h);
}

inline float half_to_float(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1f;
  uint32_t m = h & 0x3ffu;
  uint32_t out;
  if (e == 0) {
    if (m == 0) {
      out = sign;
    } else {
      float f = std::ldexp((float)m, -24);
      return sign ? -f : f;
    }
  } else if (e == 31) {
    out = sign | 0x7f800000u | (m << 13);
  } else {
    out = sign | ((e + 112) << 23) | (m << 13);
  }
  return bits_to_float(out);
}

inline uint16_t float_to_bf16(float f, int mode = 0) {
  uint32_t x = float_to_bits(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 0x40u);  // NaN silencieux
  bool neg = (x >> 31) != 0;
  uint32_t low = x & 0xffffu;
  uint32_t hi = x >> 16;
  switch (mode) {
    case 1: return (uint16_t)hi;
    case 2: return (uint16_t)((neg && low) ? hi + 1 : hi);
    case 3: return (uint16_t)((!neg && low) ? hi + 1 : hi);
    default: {
      uint32_t lsb = hi & 1u;
      uint32_t rounded = x + 0x7fffu + lsb;
      return (uint16_t)(rounded >> 16);
    }
  }
}

inline float bf16_to_float(uint16_t b) { return bits_to_float((uint32_t)b << 16); }

// tf32 : 10 bits de mantisse, arrondi au plus proche « away from zero » (cvt.rna.tf32.f32)
inline uint32_t float_to_tf32(float f) {
  uint32_t x = float_to_bits(f);
  if ((x & 0x7fffffffu) >= 0x7f800000u) return x;
  x += 0x1000u;
  return x & 0xffffe000u;
}

}  // namespace gpuemu::ptx
