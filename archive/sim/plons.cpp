// plons.cpp: water for the crash. Narrow-band FLIP on a MAC grid, cut-cell walls, ghost-fluid surface,
// and one heavy body (the car) solved together with the pressure, so the water stops the car and the car throws the water.
// Axes: x out over the water from the quay wall, y up, z along the quay (south). Metres, seconds, kg.
// Build: g++ -O3 -march=native -ffast-math -fopenmp -std=c++17 plons.cpp -o plons
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
typedef float R;
typedef size_t Z;
typedef double D;
struct V {
  R x, y, z;
};
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, R s) { return {a.x * s, a.y * s, a.z * s}; }
static inline R dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline R len(V a) { return sqrtf(dot(a, a)); }
static inline R clamp(R a, R l, R h) { return a < l ? l : a > h ? h : a; }
static inline R lerp(R a, R b, R t) { return a + (b - a) * t; }
static inline uint32_t hs(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
struct Rng {
  uint32_t s;
  Rng(uint32_t a, uint32_t b = 0, uint32_t c = 0)
      : s(hs(a * 0x9e3779b9u ^ hs(b + 0x51u) ^ hs(c * 0x85ebca6bu + 7))) {}
  R u() {
    s = hs(s + 0x9e3779b9u);
    return (s >> 8) * 0x1p-24f;
  }
};
// ---------------------------------------------------------------- grid
static int nx, ny, nz;
static Z sx, sy, sz, NN;
static R h, ox, oy, oz;
static inline Z I(int i, int j, int k) { return i + sx * (j + sy * (Z)k); }
typedef std::vector<R> F;
static F u, v, w, un, vn, wn, uw, vw, ww, uo, vo, wo, phi,
    phn;                        // velocities, new ones, weights, before-force copies
static F au, av, aw;            // open face area
static std::vector<int> ra, rb; // active x range per row (j,k)
static inline int rw(int j, int k) { return j + ny * k; }
static int JT; // rows above this are empty
#define PAR _Pragma("omp parallel for schedule(dynamic,2)")
static inline R tri(const F &a, R x, R y, R z) {
  x = clamp(x, 0, nx - .001f);
  y = clamp(y, 0, ny - .001f);
  z = clamp(z, 0, nz - .001f);
  int i = (int)x, j = (int)y, k = (int)z;
  x -= i;
  y -= j;
  z -= k;
  const R *p = &a[I(i, j, k)];
  const R *q = p + sx, *r = p + sx * sy, *s = r + sx;
  return (1 - z) * ((1 - y) * ((1 - x) * p[0] + x * p[1]) + y * ((1 - x) * q[0] + x * q[1])) +
         z * ((1 - y) * ((1 - x) * r[0] + x * r[1]) + y * ((1 - x) * s[0] + x * s[1]));
}
static inline V vel(const F &a, const F &b, const F &c, R x, R y, R z) {
  return {tri(a, x, y - .5f, z - .5f), tri(b, x - .5f, y, z - .5f), tri(c, x - .5f, y - .5f, z)};
} // cell units
static inline R phic(const F &a, R x, R y, R z) { return tri(a, x - .5f, y - .5f, z - .5f); }
// ---------------------------------------------------------------- body
struct Hull {
  int n[3];
  R h;
  V o;
  std::vector<R> d;
  R at(V p) const {
    V q = (p - o) * (1 / h);
    q = q - V{.5f, .5f, .5f};
    R out = 0;
    R m[3] = {q.x, q.y, q.z};
    for (int a = 0; a < 3; a++) {
      R c = clamp(m[a], 0, n[a] - 1.001f);
      out += (m[a] - c) * (m[a] - c);
      m[a] = c;
    }
    int i = (int)m[0], j = (int)m[1], k = (int)m[2];
    R x = m[0] - i, y = m[1] - j, z = m[2] - k;
    const R *g = &d[i + n[0] * (j + (Z)n[1] * k)];
    Z Y = n[0], X = (Z)n[0] * n[1];
    R r = (1 - z) * ((1 - y) * ((1 - x) * g[0] + x * g[1]) + y * ((1 - x) * g[Y] + x * g[Y + 1])) +
          z * ((1 - y) * ((1 - x) * g[X] + x * g[X + 1]) +
               y * ((1 - x) * g[X + Y] + x * g[X + Y + 1]));
    return r + sqrtf(out) * h;
  }
  V grad(V p) const {
    R e = h;
    V g{at({p.x + e, p.y, p.z}) - at({p.x - e, p.y, p.z}),
        at({p.x, p.y + e, p.z}) - at({p.x, p.y - e, p.z}),
        at({p.x, p.y, p.z + e}) - at({p.x, p.y, p.z - e})};
    R l = len(g);
    return l > 1e-9f ? g * (1 / l) : V{0, 1, 0};
  }
};
static Hull hull;
struct Q {
  D x, y, z, w;
};
struct Body {
  D X[3], q[4], Vv[3], W[3];
  D m, I0[3];
  D Rm[9];
  void rot() {
    D n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int a = 0; a < 4; a++)
      q[a] /= n;
    D x = q[0], y = q[1], z = q[2], s = q[3];
    D r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * s),     2 * (x * z + y * s),
              2 * (x * y + z * s),     1 - 2 * (x * x + z * z), 2 * (y * z - x * s),
              2 * (x * z - y * s),     2 * (y * z + x * s),     1 - 2 * (x * x + y * y)};
    memcpy(Rm, r, sizeof r);
  }
  V loc(V p) const {
    D a = p.x - X[0], b = p.y - X[1], c = p.z - X[2];
    return {(R)(Rm[0] * a + Rm[3] * b + Rm[6] * c), (R)(Rm[1] * a + Rm[4] * b + Rm[7] * c),
            (R)(Rm[2] * a + Rm[5] * b + Rm[8] * c)};
  }
  V dir(V p) const {
    return {(R)(Rm[0] * p.x + Rm[1] * p.y + Rm[2] * p.z),
            (R)(Rm[3] * p.x + Rm[4] * p.y + Rm[5] * p.z),
            (R)(Rm[6] * p.x + Rm[7] * p.y + Rm[8] * p.z)};
  }
  V at(V p) const {
    D a = p.x - X[0], b = p.y - X[1], c = p.z - X[2];
    return {(R)(Vv[0] + W[1] * c - W[2] * b), (R)(Vv[1] + W[2] * a - W[0] * c),
            (R)(Vv[2] + W[0] * b - W[1] * a)};
  }
  void inv(D *K, const D *I) const {
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        K[3 * a + b] = 0;
        for (int c = 0; c < 3; c++)
          K[3 * a + b] += Rm[3 * a + c] * Rm[3 * b + c] / I[c];
      }
  }
};
static Body car;
static bool hascar = true;
// ---------------------------------------------------------------- particles
struct P {
  R x, y, z, u, v, w;
};
static std::vector<P> ps, pt;
static std::vector<int> cnt;
static std::vector<Z> ks;
struct Drop {
  R x, y, z, u, v, w, r, age;
}; // r>0 spray, r<0 foam / bubble of size -r
static std::vector<Drop> dr;
static R WL, QT, BED, G = 9.81f;
static const R RB = 3.5f; // water level, quay top, bed, band in cells
static void sortp() {
  Z n = ps.size();
  pt.resize(n);
#pragma omp parallel for schedule(static)
  for (Z i = 0; i < cnt.size(); i++)
    cnt[i] = 0;
#pragma omp parallel for schedule(static)
  for (Z i = 0; i < n; i++) {
    const P &p = ps[i];
    Z c = (int)p.x + (Z)nx * ((int)p.y + (Z)ny * (int)p.z);
#pragma omp atomic
    cnt[c + 1]++;
  }
  for (Z i = 1; i < cnt.size(); i++)
    cnt[i] += cnt[i - 1];
  ks.assign(nz + 1, 0);
  for (int k = 0; k <= nz; k++)
    ks[k] = cnt[(Z)nx * ny * k];
  std::vector<int> at(cnt.begin(), cnt.end());
#pragma omp parallel for schedule(static)
  for (Z i = 0; i < n; i++) {
    const P &p = ps[i];
    Z c = (int)p.x + (Z)nx * ((int)p.y + (Z)ny * (int)p.z);
    int o;
#pragma omp atomic capture
    o = at[c]++;
    pt[o] = p;
  }
  ps.swap(pt);
}
static inline int cellcount(int i, int j, int k) {
  Z c = i + (Z)nx * (j + (Z)ny * k);
  return cnt[c + 1] - cnt[c];
}
static bool openx0(int j) {
  return oy + (j + .5f) * h > QT;
} // the street side above the quay is open air
static bool openfar(int j) { return oy + (j + .5f) * h > WL + .18f; }
// ---------------------------------------------------------------- rows
static void rows(int dil) { // from phi<0 and particles
  std::vector<int> a(ny * nz, 1 << 29), b(ny * nz, -1);
  PAR for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) {
    int r = rw(j, k), A = 1 << 29, B = -1;
    const R *f = &phn[I(0, j, k)];
    Z c = (Z)nx * (j + (Z)ny * k);
    if (cnt[c + nx] > cnt[c])
      for (int i = 0; i < nx; i++)
        if (cnt[c + i + 1] > cnt[c + i]) {
          if (i < A)
            A = i;
          B = i;
        }
    for (int i = 0; i < nx && i < A; i++)
      if (f[i] < 0) {
        A = i;
        break;
      }
    for (int i = nx - 1; i > B; i--)
      if (f[i] < 0) {
        B = i;
        break;
      }
    if (B >= 0) {
      a[r] = A;
      b[r] = B;
    }
  }
  std::vector<int> a2(a), b2(b);
  PAR for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int d = std::max(0, j - dil);
                                                                     d <= std::min(ny - 1, j + dil);
                                                                     d++) {
    a2[rw(j, k)] = std::min(a2[rw(j, k)], a[rw(d, k)]);
    b2[rw(j, k)] = std::max(b2[rw(j, k)], b[rw(d, k)]);
  }
  int top = 0;
#pragma omp parallel for reduction(max : top)
  for (int k = 0; k < nz; k++)
    for (int j = 0; j < ny; j++) {
      int A = 1 << 29, B = -1;
      for (int d = std::max(0, k - dil); d <= std::min(nz - 1, k + dil); d++) {
        A = std::min(A, a2[rw(j, d)]);
        B = std::max(B, b2[rw(j, d)]);
      }
      if (B < 0) {
        ra[rw(j, k)] = rb[rw(j, k)] = 0;
      } else {
        ra[rw(j, k)] = std::max(0, A - dil);
        rb[rw(j, k)] = std::min(nx, B + 1 + dil);
        top = std::max(top, j);
      }
    }
  JT = top + 1;
}
#define ROWS(k, j, i)                                                                              \
  PAR for (int k = 0; k < nz; k++) for (int j = 0; j < JT;                                         \
                                        j++) for (int i = ra[rw(j, k)], e_ = rb[rw(j, k)]; i < e_; \
                                                  i++)
// ---------------------------------------------------------------- multigrid
struct Lev {
  int nx, ny, nz;
  Z sx, sy;
  F ax, ay, az, dg, p, b;
  std::vector<int> ra, rb;
  Z id(int i, int j, int k) const { return i + sx * (j + sy * (Z)k); }
};
static std::vector<Lev> L;
static void mgsetup() {
  int n = 1, a = nx, b = ny, c = nz;
  while (std::max(a, std::max(b, c)) > 10 && n < 9) {
    a = (a + 1) / 2;
    b = (b + 1) / 2;
    c = (c + 1) / 2;
    n++;
  }
  L.resize(n);
  a = nx;
  b = ny;
  c = nz;
  for (int l = 0; l < n; l++) {
    Lev &g = L[l];
    g.nx = a;
    g.ny = b;
    g.nz = c;
    g.sx = a + 2;
    g.sy = b + 2;
    Z s = g.sx * g.sy * (Z)(c + 2);
    if (g.dg.size() != s) {
      g.ax.assign(s, 0);
      g.ay.assign(s, 0);
      g.az.assign(s, 0);
      g.dg.assign(s, 0);
      g.p.assign(s, 0);
      g.b.assign(s, 0);
      g.ra.assign(b * c, 0);
      g.rb.assign(b * c, 0);
    }
    a = (a + 1) / 2;
    b = (b + 1) / 2;
    c = (c + 1) / 2;
  }
}
// all level arrays carry one ghost layer: cell (i,j,k) sits at (i+1,j+1,k+1)
#define LID(g, i, j, k) ((i) + 1 + (g).sx * ((j) + 1 + (g).sy * (Z)((k) + 1)))
#define LROW(g)                                                                                    \
  _Pragma("omp parallel for schedule(static)") for (int k = 0; k < (g).nz;                         \
                                                    k++) for (int j = 0; j < (g).ny; j++)
static void coarsen() {
  for (Z l = 1; l < L.size(); l++) {
    Lev &f = L[l - 1], &c = L[l];
    LROW(c) {
      int A = 1 << 29, B = -1;
      for (int q = 0; q < 4; q++) {
        int J = 2 * j + (q & 1), K = 2 * k + (q >> 1);
        if (J >= f.ny || K >= f.nz)
          continue;
        int r = J + f.ny * K;
        if (f.rb[r] > f.ra[r]) {
          A = std::min(A, f.ra[r]);
          B = std::max(B, f.rb[r]);
        }
      }
      int r = j + c.ny * k;
      c.ra[r] = B < 0 ? 0 : A / 2;
      c.rb[r] = B < 0 ? 0 : (B + 1) / 2;
      R *ax = &c.ax[LID(c, -1, j, k)], *ay = &c.ay[LID(c, -1, j, k)], *az = &c.az[LID(c, -1, j, k)],
        *dg = &c.dg[LID(c, -1, j, k)];
      for (int i = 0; i < c.nx + 2; i++)
        ax[i] = ay[i] = az[i] = dg[i] = 0;
      for (int i = c.ra[r]; i < c.rb[r]; i++) {
        D X = 0, Y = 0, ZZ = 0, E = 0;
        bool any = false;
        for (int q = 0; q < 8; q++) {
          int a = 2 * i + (q & 1), b = 2 * j + (q >> 1 & 1), d = 2 * k + (q >> 2);
          if (a >= f.nx || b >= f.ny || d >= f.nz)
            continue;
          Z o = LID(f, a, b, d);
          if (f.dg[o] <= 0)
            continue;
          any = true;
          E += f.dg[o] - f.ax[o] - f.ax[o - 1] - f.ay[o] - f.ay[o - f.sx] - f.az[o] -
               f.az[o - f.sx * f.sy];
          if (q & 1)
            X += f.ax[o];
          if (q & 2)
            Y += f.ay[o];
          if (q & 4)
            ZZ += f.az[o];
        }
        ax[i + 1] = .5 * X;
        ay[i + 1] = .5 * Y;
        az[i + 1] = .5 * ZZ;
        dg[i + 1] = any ? std::max(.5 * E, 1e-7) : -1;
      }
    }
    // full diagonal needs the neighbours' face terms
    LROW(c) {
      int r = j + c.ny * k;
      for (int i = c.ra[r]; i < c.rb[r]; i++) {
        Z o = LID(c, i, j, k);
        if (c.dg[o] > 0)
          c.b[o] = c.dg[o] + c.ax[o] + c.ax[o - 1] + c.ay[o] + c.ay[o - c.sx] + c.az[o] +
                   c.az[o - c.sx * c.sy];
        else
          c.b[o] = 0;
      }
    }
    LROW(c) {
      int r = j + c.ny * k;
      for (int i = c.ra[r]; i < c.rb[r]; i++) {
        Z o = LID(c, i, j, k);
        c.dg[o] = c.b[o];
      }
    }
  }
}
static void gs(Lev &g, F &p, const F &b, int col) {
  Z Y = g.sx, X = g.sx * g.sy;
  LROW(g) {
    int r = j + g.ny * k, e = g.rb[r];
    Z o0 = LID(g, 0, j, k);
    R *q = &p[o0];
    const R *B = &b[o0], *ax = &g.ax[o0], *ay = &g.ay[o0], *az = &g.az[o0], *d = &g.dg[o0];
    int i = g.ra[r];
    if ((i + j + k + col) & 1)
      i++;
#pragma omp simd
    for (int m = i; m < e; m += 2)
      if (d[m] > 0)
        q[m] = (B[m] + ax[m] * q[m + 1] + ax[m - 1] * q[m - 1] + ay[m] * q[m + Y] +
                ay[(long)m - (long)Y] * q[(long)m - (long)Y] + az[m] * q[m + X] +
                az[(long)m - (long)X] * q[(long)m - (long)X]) /
               d[m];
  }
}
static void vcycle(Z l) {
  Lev &g = L[l];
  LROW(g) {
    int r = j + g.ny * k;
    R *q = &g.p[LID(g, 0, j, k)];
    for (int i = g.ra[r]; i < g.rb[r]; i++)
      q[i] = 0;
  }
  if (l + 1 == L.size()) {
    for (int s = 0; s < 24; s++) {
      gs(g, g.p, g.b, 0);
      gs(g, g.p, g.b, 1);
    }
    for (int s = 0; s < 24; s++) {
      gs(g, g.p, g.b, 1);
      gs(g, g.p, g.b, 0);
    }
    return;
  }
  for (int s = 0; s < 2; s++) {
    gs(g, g.p, g.b, 0);
    gs(g, g.p, g.b, 1);
  }
  Lev &c = L[l + 1];
  Z Y = g.sx, X = g.sx * g.sy;
  LROW(c) {
    int r = j + c.ny * k;
    for (int i = c.ra[r]; i < c.rb[r]; i++) {
      D s = 0;
      for (int q = 0; q < 8; q++) {
        int a = 2 * i + (q & 1), b = 2 * j + (q >> 1 & 1), d = 2 * k + (q >> 2);
        if (a >= g.nx || b >= g.ny || d >= g.nz)
          continue;
        Z o = LID(g, a, b, d);
        if (g.dg[o] <= 0)
          continue;
        const R *p = &g.p[o];
        s += g.b[o] - g.dg[o] * p[0] + g.ax[o] * p[1] + g.ax[o - 1] * p[-1] + g.ay[o] * p[Y] +
             g.ay[o - Y] * p[-(long)Y] + g.az[o] * p[X] + g.az[o - X] * p[-(long)X];
      }
      c.b[LID(c, i, j, k)] = s;
    }
  }
  vcycle(l + 1);
  LROW(g) {
    int r = j + g.ny * k;
    R *q = &g.p[LID(g, 0, j, k)];
    const R *d = &g.dg[LID(g, 0, j, k)];
    const R *C = &c.p[LID(c, 0, j / 2, k / 2)];
    for (int i = g.ra[r]; i < g.rb[r]; i++)
      if (d[i] > 0)
        q[i] += C[i >> 1];
  }
  for (int s = 0; s < 2; s++) {
    gs(g, g.p, g.b, 1);
    gs(g, g.p, g.b, 0);
  }
}
// ---------------------------------------------------------------- coupling cells
struct Cc {
  Z o;
  int i, j, k;
  R s[6];
}; // level-0 id, face area vector and moment
static std::vector<Cc> cc;
static D Km[36]; // rho h^3 * inverse mass matrix
static void Jp(const F &p, D *f) {
  D s[6] = {0};
#pragma omp parallel for reduction(+ : s[ : 6]) schedule(static)
  for (Z n = 0; n < cc.size(); n++)
    for (int a = 0; a < 6; a++)
      s[a] += (D)cc[n].s[a] * p[cc[n].o];
  for (int a = 0; a < 6; a++)
    f[a] = s[a];
}
static F pr, rr, pp, ap;
static int its;
static D rel;
static D ddot(const F &a, const F &b) {
  Lev &g = L[0];
  D s = 0;
#pragma omp parallel for reduction(+ : s) schedule(static)
  for (int k = 0; k < g.nz; k++)
    for (int j = 0; j < g.ny; j++) {
      int r = j + g.ny * k;
      const R *x = &a[LID(g, 0, j, k)], *y = &b[LID(g, 0, j, k)];
      R t = 0;
      for (int i = g.ra[r]; i < g.rb[r]; i++)
        t += x[i] * y[i];
      s += t;
    }
  return s;
}
static void amul(const F &p, F &o) {
  Lev &g = L[0];
  Z Y = g.sx, X = g.sx * g.sy;
  LROW(g) {
    int r = j + g.ny * k;
    Z q = LID(g, 0, j, k);
    const R *x = &p[q], *ax = &g.ax[q], *ay = &g.ay[q], *az = &g.az[q], *d = &g.dg[q];
    R *t = &o[q];
#pragma omp simd
    for (int i = g.ra[r]; i < g.rb[r]; i++)
      t[i] = d[i] > 0 ? d[i] * x[i] - ax[i] * x[i + 1] - ax[i - 1] * x[i - 1] - ay[i] * x[i + Y] -
                            ay[(long)i - (long)Y] * x[(long)i - (long)Y] - az[i] * x[i + X] -
                            az[(long)i - (long)X] * x[(long)i - (long)X]
                      : 0;
  }
  if (!cc.empty()) {
    D f[6], a[6];
    Jp(p, f);
    for (int m = 0; m < 6; m++) {
      a[m] = 0;
      for (int n = 0; n < 6; n++)
        a[m] += Km[6 * m + n] * f[n];
    }
#pragma omp parallel for schedule(static)
    for (Z n = 0; n < cc.size(); n++) {
      D s = 0;
      for (int m = 0; m < 6; m++)
        s += cc[n].s[m] * a[m];
      o[cc[n].o] += s;
    }
  }
}
static void solve(D tol, int maxit) {
  Lev &g = L[0];
  auto each = [&](auto fn) {
    LROW(g) {
      int r = j + g.ny * k;
      Z q = LID(g, 0, j, k);
      for (int i = g.ra[r]; i < g.rb[r]; i++)
        fn(q + i);
    }
  };
  // pr holds the warm start, rr the right-hand side
  each([&](Z q) {
    if (g.dg[q] <= 0)
      pr[q] = 0;
  });
  D b0 = sqrt(ddot(rr, rr));
  amul(pr, ap);
  each([&](Z q) { rr[q] -= ap[q]; });
  D r0 = sqrt(ddot(rr, rr));
  if (r0 > b0) {
    amul(pr, ap);
    each([&](Z q) {
      rr[q] += ap[q];
      pr[q] = 0;
    });
  }
  D rz = 0;
  its = 0;
  rel = 1;
  if (b0 < 1e-12)
    return;
  for (; its < maxit; its++) {
    rel = sqrt(ddot(rr, rr)) / b0;
    if (rel < tol)
      break;
    each([&](Z q) { g.b[q] = rr[q]; });
    vcycle(0);
    D z = ddot(rr, g.p);
    D be = its ? z / rz : 0;
    rz = z;
    each([&](Z q) { pp[q] = g.p[q] + be * pp[q]; });
    amul(pp, ap);
    D al = rz / ddot(pp, ap);
    each([&](Z q) {
      pr[q] += al * pp[q];
      rr[q] -= al * ap[q];
    });
  }
}
#include "plons_step.h"
