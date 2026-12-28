// plons_step.h: one time step of plons.cpp, the spray, the surface mesh and the main loop
static F pha, ua, va, wa;
static std::vector<uint8_t> fu, fv, fw;
static std::map<std::string, D> par;
static D arg(const char *k, D d) {
  auto i = par.find(k);
  return i == par.end() ? d : i->second;
}
static inline V W3(R x, R y, R z) { return {ox + x * h, oy + y * h, oz + z * h}; }
static inline R sdc(R x, R y, R z) {
  return hascar ? hull.at(car.loc(W3(x, y, z))) / h : 99.f;
} // car distance in cells
static void fill(F &a, R c) {
#pragma omp parallel for schedule(static)
  for (Z i = 0; i < a.size(); i++)
    a[i] = c;
}
static const R BIG = 20;
static void p2g() {
  fill(un, 0);
  fill(vn, 0);
  fill(wn, 0);
  fill(uw, 0);
  fill(vw, 0);
  fill(ww, 0);
  fill(phn, BIG);
  for (int col = 0; col < 2; col++) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int b = col; b < (nz + 3) / 4; b += 2)
      for (Z n = ks[4 * b]; n < ks[std::min(nz, 4 * b + 4)]; n++) {
        const P &p = ps[n];
        auto sp = [&](F &a, F &s, R x, R y, R z, R q) {
          int i = (int)floorf(x), j = (int)floorf(y), k = (int)floorf(z);
          x -= i;
          y -= j;
          z -= k;
          for (int c = 0; c < 8; c++) {
            int I0 = i + (c & 1), J = j + (c >> 1 & 1), K = k + (c >> 2);
            if (I0 < 0 || J < 0 || K < 0 || I0 > nx || J > ny || K > nz)
              continue;
            R w = ((c & 1) ? x : 1 - x) * ((c & 2) ? y : 1 - y) * ((c & 4) ? z : 1 - z);
            Z o = I(I0, J, K);
            a[o] += w * q;
            s[o] += w;
          }
        };
        sp(un, uw, p.x, p.y - .5f, p.z - .5f, p.u);
        sp(vn, vw, p.x - .5f, p.y, p.z - .5f, p.v);
        sp(wn, ww, p.x - .5f, p.y - .5f, p.z, p.w);
        int i = (int)p.x, j = (int)p.y, k = (int)p.z;
        for (int c = -1; c < 2; c++)
          for (int d = -1; d < 2; d++)
            for (int e = -1; e < 2; e++) {
              int a = i + e, B = j + d, C = k + c;
              if (a < 0 || B < 0 || C < 0 || a >= nx || B >= ny || C >= nz)
                continue;
              R X = p.x - a - .5f, Y = p.y - B - .5f, ZZ = p.z - C - .5f,
                q = sqrtf(X * X + Y * Y + ZZ * ZZ) - .88f;
              R &t = phn[I(a, B, C)];
              if (q < t)
                t = q;
            }
      }
  }
}
static int bx0, bx1, by0, by1, bz0, bz1; // cells the car may touch
static void carbox() {
  R r = 2.95f / h;
  V c = {(R)((car.X[0] - ox) / h), (R)((car.X[1] - oy) / h), (R)((car.X[2] - oz) / h)};
  bx0 = std::max(0, (int)(c.x - r));
  bx1 = std::min(nx, (int)(c.x + r) + 1);
  by0 = std::max(0, (int)(c.y - r));
  by1 = std::min(ny, (int)(c.y + r) + 1);
  bz0 = std::max(0, (int)(c.z - r));
  bz1 = std::min(nz, (int)(c.z + r) + 1);
  if (!hascar)
    bx1 = bx0;
}
static void combine() { // interior from the advected level set, the surface from the particles
  ROWS(k, j, i) {
    R &a = phn[I(i, j, k)];
    a = std::min(a, std::max(pha[I(i, j, k)] + 1.f, -BIG));
  }
  // nothing inside the car; a thin skin of liquid cells just under its surface closes the cut cells
  PAR for (int k = bz0; k < bz1; k++) for (int j = by0; j < by1; j++) for (int i = bx0; i < bx1;
                                                                           i++) {
    R s = sdc(i + .5f, j + .5f, k + .5f);
    if (s < 1.2f) {
      R &a = phn[I(i, j, k)];
      if (s < -1.f)
        a = std::max(a, -s);
      else if (s < 0 && a < .6f)
        a = std::min(a, -.5f);
    }
  }
  // distance by chamfer sweeps, only to know how deep a cell lies
  static F d;
  d.resize(phn.size());
  ROWS(k, j, i) {
    Z o = I(i, j, k);
    R a = phn[o];
    bool in = a < 0, e = false;
    if (i + 1 < nx)
      e |= (phn[o + 1] < 0) != in;
    if (i)
      e |= (phn[o - 1] < 0) != in;
    if (j + 1 < ny)
      e |= (phn[o + sx] < 0) != in;
    if (j)
      e |= (phn[o - sx] < 0) != in;
    if (k + 1 < nz)
      e |= (phn[o + sx * sy] < 0) != in;
    if (k)
      e |= (phn[o - sx * sy] < 0) != in;
    d[o] = e ? std::min(fabsf(a), 1.f) : BIG;
  }
  for (int s = 0; s < 7; s++) {
    static F t;
    t.resize(d.size());
    ROWS(k, j, i) {
      Z o = I(i, j, k);
      R m = d[o];
      if (m > s + .9f) {
        if (i + 1 < nx)
          m = std::min(m, d[o + 1] + 1);
        if (i)
          m = std::min(m, d[o - 1] + 1);
        if (j + 1 < ny)
          m = std::min(m, d[o + sx] + 1);
        if (j)
          m = std::min(m, d[o - sx] + 1);
        if (k + 1 < nz)
          m = std::min(m, d[o + sx * sy] + 1);
        if (k)
          m = std::min(m, d[o - sx * sy] + 1);
      }
      t[o] = m;
    }
    ROWS(k, j, i) d[I(i, j, k)] = t[I(i, j, k)];
  }
  ROWS(k, j, i) {
    Z o = I(i, j, k);
    if (d[o] > 1.f)
      phn[o] = phn[o] < 0 ? -std::min(d[o], BIG) : std::max(phn[o], std::min(d[o], BIG));
  }
}
static void blend() { // particle velocities near the surface, advected grid velocities below
  auto one = [&](F &n, F &s, F &a, F &o, int dx, int dy, int dz) {
    PAR for (int k = 0; k < nz + dz; k++) for (int j = 0; j < std::min(ny, JT + 1) + dy; j++) {
      int r = rw(std::min(j, ny - 1), std::min(k, nz - 1));
      for (int i = ra[r], e = std::min(nx + dx, rb[r] + 1); i < e; i++) {
        Z q = I(i, j, k);
        R A = phn[I(std::min(i, nx - 1), std::min(j, ny - 1), std::min(k, nz - 1))],
          B = phn[I(std::max(i - dx, 0), std::max(j - dy, 0), std::max(k - dz, 0))];
        R f = .5f * (A + B), t = s[q] > 1e-4f ? clamp(f + RB - .5f, 0, 1) : 0;
        o[q] = t > 0 ? lerp(a[q], n[q] / s[q], t) : a[q];
      }
    }
  };
  one(un, uw, ua, u, 1, 0, 0);
  one(vn, vw, va, v, 0, 1, 0);
  one(wn, ww, wa, w, 0, 0, 1);
}
static R fi(R a, R b) { return a < 0 && b < 0 ? 1 : a < 0 ? a / (a - b) : b < 0 ? b / (b - a) : 0; }
static R fi4(R a, R b, R c, R d) {
  R l[4] = {a, b, c, d};
  int n = (a < 0) + (b < 0) + (c < 0) + (d < 0);
  if (n == 4)
    return 1;
  if (n == 0)
    return 0;
  auto rt = [&] {
    R t = l[0];
    l[0] = l[1];
    l[1] = l[2];
    l[2] = l[3];
    l[3] = t;
  };
  if (n == 3) {
    while (l[0] < 0)
      rt();
    return 1 - .5f * (1 - fi(l[0], l[3])) * (1 - fi(l[0], l[1]));
  }
  if (n == 1) {
    while (l[0] >= 0)
      rt();
    return .5f * fi(l[0], l[3]) * fi(l[0], l[1]);
  }
  while (l[0] >= 0 || !(l[1] < 0 || l[2] < 0))
    rt();
  if (l[1] < 0)
    return .5f * (fi(l[0], l[3]) + fi(l[1], l[2]));
  R m = .25f * (l[0] + l[1] + l[2] + l[3]);
  if (m < 0) {
    R s = 0;
    s += .5f * (1 - fi(l[0], l[3])) * (1 - fi(l[2], l[3]));
    s += .5f * (1 - fi(l[2], l[1])) * (1 - fi(l[0], l[1]));
    return 1 - s;
  }
  return .5f * fi(l[0], l[1]) * fi(l[0], l[3]) + .5f * fi(l[2], l[1]) * fi(l[2], l[3]);
}
static void walls() {
  fill(au, 1);
  fill(av, 1);
  fill(aw, 1);
  PAR for (int k = 0; k <= nz; k++) for (int j = 0; j <= ny; j++) {
    if (j < ny && k < nz) {
      au[I(0, j, k)] = openx0(j);
      au[I(nx, j, k)] = openfar(j);
    }
    for (int i = 0; i <= nx; i++) {
      if (j == 0)
        av[I(i, 0, k)] = 0;
      if ((k == 0 || k == nz) && j < ny)
        aw[I(i, j, k)] = openfar(j);
    }
  }
  if (!hascar)
    return;
  int X = bx1 - bx0 + 1, Y = by1 - by0 + 1, ZZ = bz1 - bz0 + 1;
  static std::vector<R> s;
  s.resize((Z)X * Y * ZZ);
  auto S = [&](int i, int j, int k) -> R & {
    return s[(i - bx0) + (Z)X * ((j - by0) + (Z)Y * (k - bz0))];
  };
  PAR for (int k = bz0; k <= bz1; k++) for (int j = by0; j <= by1; j++) for (int i = bx0; i <= bx1;
                                                                             i++) S(i, j, k) =
      sdc(i, j, k);
  auto op = [](R f) {
    f = 1 - f;
    return f < .03f ? 0.f : f;
  };
  PAR for (int k = bz0; k < bz1; k++) for (int j = by0; j < by1; j++) for (int i = bx0; i < bx1;
                                                                           i++) {
    Z q = I(i, j, k);
    R a = S(i, j, k);
    if (a > 4)
      continue;
    if (i)
      au[q] *= op(fi4(a, S(i, j + 1, k), S(i, j + 1, k + 1), S(i, j, k + 1)));
    if (j)
      av[q] *= op(fi4(a, S(i + 1, j, k), S(i + 1, j, k + 1), S(i, j, k + 1)));
    if (k)
      aw[q] *= op(fi4(a, S(i + 1, j, k), S(i + 1, j + 1, k), S(i, j + 1, k)));
  }
}
static R VC = 0;
static R theta(R a, R b) { return clamp(a / (a - b), .08f, 1.f); }
static void project(D dt) {
  Lev &g = L[0];
  Z SX = sx, SY = sx * sy;
// liquid rows
#pragma omp parallel for schedule(static)
  for (int k = 0; k < nz; k++)
    for (int j = 0; j < ny; j++) {
      int r = rw(j, k), A = 1 << 29, B = -1;
      if (j < JT)
        for (int i = ra[r]; i < rb[r]; i++)
          if (phn[I(i, j, k)] < 0) {
            if (A > i)
              A = i;
            B = i;
          }
      Z q = LID(g, -1, j, k);
      int oa = g.ra[r], ob = g.rb[r];
      for (int i = oa; i < ob + 2; i++)
        g.ax[q + i] = g.ay[q + i] = g.az[q + i] = g.dg[q + i] = 0;
      g.ra[r] = B < 0 ? 0 : A;
      g.rb[r] = B + 1;
    }
  static std::vector<std::vector<Cc>> tc;
  tc.assign(omp_get_max_threads(), {});
  D rh3 = 1000. * h * h * h;
  LROW(g) {
    int r = j + ny * k;
    for (int i = g.ra[r]; i < g.rb[r]; i++) {
      Z o = I(i, j, k), q = LID(g, i, j, k);
      R f = phn[o];
      rr[q] = 0;
      if (f >= 0) {
        g.dg[q] = 0;
        continue;
      }
      R d = 0, b = 0;
      R ws[6] = {au[o], au[o + 1], av[o], av[o + SX], aw[o], aw[o + SY]},
        us[6] = {u[o], u[o + 1], v[o], v[o + SX], w[o], w[o + SY]};
      for (int c = 0; c < 6; c++) {
        R W = ws[c];
        if (W <= 0) {
          if (c == 1)
            g.ax[q] = 0;
          if (c == 3)
            g.ay[q] = 0;
          if (c == 5)
            g.az[q] = 0;
          continue;
        }
        b -= (c & 1 ? 1 : -1) * W * us[c];
        int a = i + (c == 1) - (c == 0), B = j + (c == 3) - (c == 2), C = k + (c == 5) - (c == 4);
        bool out = a < 0 || B < 0 || C < 0 || a >= nx || B >= ny || C >= nz;
        R n = out ? 1.f : phn[I(a, B, C)];
        if (!out && n < 0) {
          d += W;
          if (c == 1)
            g.ax[q] = W;
          if (c == 3)
            g.ay[q] = W;
          if (c == 5)
            g.az[q] = W;
        } else {
          d += W / theta(f, n);
          if (c == 1)
            g.ax[q] = 0;
          if (c == 3)
            g.ay[q] = 0;
          if (c == 5)
            g.az[q] = 0;
        }
      }
      if (hascar && i >= bx0 && i < bx1 && j >= by0 && j < by1 && k >= bz0 && k < bz1 && i > 0 &&
          i < nx - 1 && j > 0 && k > 0 && k < nz - 1) {
        V s{ws[0] - ws[1], ws[2] - ws[3], ws[4] - ws[5]};
        if (d > 0 && dot(s, s) > 1e-9f) {
          V c = W3(i + .5f, j + .5f, k + .5f), U = car.at(c);
          b -= dot(s, U);
          V rl{(R)(c.x - car.X[0]), (R)(c.y - car.X[1]), (R)(c.z - car.X[2])}, m = cross(rl, s);
          tc[omp_get_thread_num()].push_back(Cc{q, i, j, k, {s.x, s.y, s.z, m.x, m.y, m.z}});
        }
      }
      if (d < 1e-6f) {
        g.dg[q] = 0;
        rr[q] = 0;
      } else {
        g.dg[q] = d;
        rr[q] = f > -RB ? b - VC : b;
      }
    }
  }
  cc.clear();
  for (auto &t : tc)
    cc.insert(cc.end(), t.begin(), t.end());
  memset(Km, 0, sizeof Km);
  if (hascar) {
    D K[9];
    car.inv(K, car.I0);
    for (int a = 0; a < 3; a++) {
      Km[7 * a] = rh3 / car.m;
      for (int b = 0; b < 3; b++)
        Km[6 * (a + 3) + b + 3] = rh3 * K[3 * a + b];
    }
  }
  coarsen();
  solve(arg("tol", 2e-4), (int)arg("maxit", 60));
  std::fill(fu.begin(), fu.end(), 0);
  std::fill(fv.begin(), fv.end(), 0);
  std::fill(fw.begin(), fw.end(), 0);
  auto up = [&](F &U, F &A, std::vector<uint8_t> &V_, int dx, int dy, int dz) {
    PAR for (int k = 0; k < nz + dz; k++) for (int j = 0; j < std::min(ny, JT) + dy; j++) {
      int r = rw(std::min(j, ny - 1), std::min(k, nz - 1));
      int r2 = rw(std::max(j - dy, 0), std::max(k - dz, 0));
      for (int i = std::min(ra[r], ra[r2]), e = std::min(nx + dx, std::max(rb[r], rb[r2]) + 1);
           i < e; i++) {
        Z o = I(i, j, k);
        bool ia = i - dx >= 0 && j - dy >= 0 && k - dz >= 0 && i < nx + dx,
             ib = i < nx && j < ny && k < nz;
        if (A[o] <= 0) {
          if (!ia || !ib) {
            U[o] = 0;
            V_[o] = 1;
          }
          continue;
        }
        R fa = ia ? phn[I(i - dx, j - dy, k - dz)] : 1, fb = ib ? phn[I(i, j, k)] : 1;
        if (fa >= 0 && fb >= 0)
          continue;
        R pa = ia ? pr[LID(L[0], i - dx, j - dy, k - dz)] : 0, pb = ib ? pr[LID(L[0], i, j, k)] : 0;
        if (fa < 0 && fb < 0)
          U[o] -= pb - pa;
        else if (fa < 0)
          U[o] -= -pa / theta(fa, fb);
        else
          U[o] -= pb / theta(fb, fa);
        V_[o] = 1;
      }
    }
  };
  up(u, au, fu, 1, 0, 0);
  up(v, av, fv, 0, 1, 0);
  up(w, aw, fw, 0, 0, 1);
  if (hascar) {
    D f[6];
    Jp(pr, f);
    for (int a = 0; a < 6; a++) {
      D s = 0;
      for (int b = 0; b < 6; b++)
        s += Km[6 * a + b] * f[b];
      (a < 3 ? car.Vv[a] : car.W[a - 3]) += s;
    }
  }
}
static void extrap(int n) {
  auto one = [&](F &U, std::vector<uint8_t> &f, int dx, int dy, int dz) {
    for (int s = 1; s <= n; s++) {
      PAR for (int k = 0; k < nz + dz; k++) for (int j = 0; j < std::min(ny, JT) + dy; j++) {
        int r = rw(std::min(j, ny - 1), std::min(k, nz - 1));
        for (int i = ra[r], e = std::min(nx + dx, rb[r] + 1); i < e; i++) {
          Z o = I(i, j, k);
          if (f[o])
            continue;
          R t = 0;
          int c = 0;
          auto q = [&](bool ok, Z m) {
            if (ok && f[m] && f[m] <= s) {
              t += U[m];
              c++;
            }
          };
          q(i > 0, o - 1);
          q(i + 1 < nx + dx, o + 1);
          q(j > 0, o - sx);
          q(j + 1 < ny + dy, o + sx);
          q(k > 0, o - sx * sy);
          q(k + 1 < nz + dz, o + sx * sy);
          if (c) {
            U[o] = t / c;
            f[o] = s + 1;
          }
        }
      }
    }
    PAR for (int k = 0; k < nz + dz; k++) for (int j = 0; j < std::min(ny, JT) + dy; j++) {
      int r = rw(std::min(j, ny - 1), std::min(k, nz - 1));
      for (int i = ra[r], e = std::min(nx + dx, rb[r] + 1); i < e; i++) {
        Z o = I(i, j, k);
        if (!f[o])
          U[o] = 0;
      }
    }
  };
  one(u, fu, 1, 0, 0);
  one(v, fv, 0, 1, 0);
  one(w, fw, 0, 0, 1);
}
static bool domain(R &x, R &y, R &z, R *vx = 0, R *vy = 0,
                   R *vz = 0) { // false = left through an open side
  const R e = .02f;
  if (y < e) {
    y = e;
    if (vy && *vy < 0)
      *vy = 0;
  }
  if (y > ny - 1.f)
    return false;
  int j = (int)y;
  if (x < e) {
    if (openx0(j))
      return false;
    x = e;
    if (vx && *vx < 0)
      *vx = 0;
  }
  if (x > nx - e) {
    if (openfar(j))
      return false;
    x = nx - e;
    if (vx && *vx > 0)
      *vx = 0;
  }
  if (z < e) {
    if (openfar(j))
      return false;
    z = e;
    if (vz && *vz < 0)
      *vz = 0;
  }
  if (z > nz - e) {
    if (openfar(j))
      return false;
    z = nz - e;
    if (vz && *vz > 0)
      *vz = 0;
  }
  return true;
}
static void offcar(P &p) {
  R s = sdc(p.x, p.y, p.z);
  if (s < .12f) {
    V W = W3(p.x, p.y, p.z), n = car.dir(hull.grad(car.loc(W)));
    R d = .12f - s;
    p.x += n.x * d;
    p.y += n.y * d;
    p.z += n.z * d;
    V U = car.at(W);
    R q = (p.u - U.x) * n.x + (p.v - U.y) * n.y + (p.w - U.z) * n.z;
    if (q < 0) {
      p.u -= q * n.x;
      p.v -= q * n.y;
      p.w -= q * n.z;
    }
  }
}
static bool nearcar(R x, R y, R z) {
  return hascar && x >= bx0 && x < bx1 && y >= by0 && y < by1 && z >= bz0 && z < bz1;
}
static void advect(D dt) {
  R c = dt / h;
#pragma omp parallel for schedule(static, 4096)
  for (Z n = 0; n < ps.size(); n++) {
    P &p = ps[n];
    V a = vel(u, v, w, p.x, p.y, p.z),
      b = vel(u, v, w, p.x + .5f * c * a.x, p.y + .5f * c * a.y, p.z + .5f * c * a.z),
      e = vel(u, v, w, p.x + .75f * c * b.x, p.y + .75f * c * b.y, p.z + .75f * c * b.z);
    p.x += c * (2 * a.x + 3 * b.x + 4 * e.x) / 9;
    p.y += c * (2 * a.y + 3 * b.y + 4 * e.y) / 9;
    p.z += c * (2 * a.z + 3 * b.z + 4 * e.z) / 9;
    if (!domain(p.x, p.y, p.z, &p.u, &p.v, &p.w))
      p.x = -1;
  }
  fill(pha, BIG);
  ROWS(k, j, i) {
    V a = vel(u, v, w, i + .5f, j + .5f, k + .5f),
      b = vel(u, v, w, i + .5f - .5f * c * a.x, j + .5f - .5f * c * a.y, k + .5f - .5f * c * a.z);
    pha[I(i, j, k)] = phic(phi, i + .5f - c * b.x, j + .5f - c * b.y, k + .5f - c * b.z);
  }
  auto one = [&](F &o, F &U, int cn, int dx, int dy, int dz) {
    PAR for (int k = 0; k < nz + dz; k++) for (int j = 0; j < std::min(ny, JT) + dy; j++) {
      int r = rw(std::min(j, ny - 1), std::min(k, nz - 1));
      for (int i = ra[r], e = std::min(nx + dx, rb[r] + 1); i < e; i++) {
        R x = i + (dx ? 0 : .5f), y = j + (dy ? 0 : .5f), z = k + (dz ? 0 : .5f);
        V a = vel(u, v, w, x, y, z),
          b = vel(u, v, w, x - .5f * c * a.x, y - .5f * c * a.y, z - .5f * c * a.z);
        x -= c * b.x;
        y -= c * b.y;
        z -= c * b.z;
        o[I(i, j, k)] = cn == 0   ? tri(U, x, y - .5f, z - .5f)
                        : cn == 1 ? tri(U, x - .5f, y, z - .5f)
                                  : tri(U, x - .5f, y - .5f, z);
      }
    }
  };
  one(ua, u, 0, 1, 0, 0);
  one(va, v, 1, 0, 1, 0);
  one(wa, w, 2, 0, 0, 1);
}
static void compact() {
  int T = omp_get_max_threads();
  std::vector<Z> c(T + 1, 0);
#pragma omp parallel num_threads(T)
  {
    int t = omp_get_thread_num();
    Z n = ps.size(), a = n * t / T, b = n * (t + 1) / T, q = 0;
    for (Z i = a; i < b; i++)
      q += ps[i].x >= 0;
    c[t + 1] = q;
#pragma omp barrier
#pragma omp single
    {
      for (int i = 0; i < T; i++)
        c[i + 1] += c[i];
      pt.resize(c[T]);
    }
    q = c[t];
    for (Z i = a; i < b; i++)
      if (ps[i].x >= 0)
        pt[q++] = ps[i];
  }
  ps.swap(pt);
}
static int stepn = 0;
static D tnow = 0;
static void burst(std::vector<Drop> &o, const P &p, Rng &g, int n,
                  R big) { // one lost parcel of water becomes a spread of droplets
  R sp = len({p.u, p.v, p.w});
  for (int c = 0; c < n; c++) {
    R q = g.u();
    R r = big * (.10f + .55f * q * q * q) * h;
    V d{g.u() - .5f, g.u() - .5f, g.u() - .5f};
    o.push_back(Drop{p.x + d.x * 1.1f, p.y + d.y * 1.1f, p.z + d.z * 1.1f,
                     p.u + (g.u() - .5f) * sp * .16f, p.v + (g.u() - .5f) * sp * .16f,
                     p.w + (g.u() - .5f) * sp * .16f, r, 0});
  }
}
static void g2p(D dt) {
  R f = 1 - clamp(2.5 * dt, 0, .2);
  int T = omp_get_max_threads();
  static std::vector<std::vector<Drop>> nd;
  static std::vector<std::vector<P>> np;
  nd.assign(T, {});
  np.assign(T, {});
  R kt = arg("mist", 1.);
#pragma omp parallel for schedule(dynamic, 1)
  for (int k = 0; k < nz; k++) {
    Rng g(stepn, k);
    auto &D_ = nd[omp_get_thread_num()];
    for (Z n = ks[k]; n < ks[k + 1]; n++) {
      P &p = ps[n];
      V a = vel(u, v, w, p.x, p.y, p.z), b = vel(uo, vo, wo, p.x, p.y, p.z);
      V dv{p.u - b.x, p.v - b.y, p.w - b.z};
      p.u = a.x + f * dv.x;
      p.v = a.y + f * dv.y;
      p.w = a.z + f * dv.z;
      R s = sqrtf(p.u * p.u + p.v * p.v + p.w * p.w);
      if (s > 45) {
        R q = 45 / s;
        p.u *= q;
        p.v *= q;
        p.w *= q;
      }
      R d = phic(phn, p.x, p.y, p.z);
      if (d < -RB - .6f) {
        p.x = -1;
        continue;
      }
      if (nearcar(p.x, p.y, p.z)) {
        R q = sdc(p.x, p.y, p.z);
        if (q < -2.5f) {
          p.x = -1;
          continue;
        }
        if (q < .12f)
          offcar(p);
      }
      if (d > -.9f) {
        int i = (int)p.x, j = (int)p.y, c = 0;
        for (int x = -1; x < 2 && c < 5; x++)
          for (int y = -1; y < 2 && c < 5; y++)
            for (int z = -1; z < 2; z++)
              if (i + x >= 0 && i + x < nx && j + y >= 0 && j + y < ny && k + z >= 0 && k + z < nz)
                c += cellcount(i + x, j + y, k + z);
        if (c <= 4 && j * h + oy > WL + .03f) {
          burst(D_, p, g, 9, 1.f);
          p.x = -1;
          continue;
        }
        // fine mist torn off fast, disturbed water
        R q = sqrtf(dot(dv, dv)), e = clamp((q - .7f) / 3.f, 0, 1) * clamp((s - 2.f) / 7.f, 0, 1);
        if (g.u() < e * kt * dt * 30)
          burst(D_, p, g, 3, .42f);
      }
    }
  }
// keep the band filled, thin out crowds
#pragma omp parallel for schedule(dynamic, 1)
  for (int k = 0; k < nz; k++) {
    Rng g(stepn, k, 77);
    auto &N = np[omp_get_thread_num()];
    for (int j = 0; j < JT; j++)
      for (int i = ra[rw(j, k)]; i < rb[rw(j, k)]; i++) {
        R d = phn[I(i, j, k)];
        Z c = i + (Z)nx * (j + (Z)ny * k);
        int n = cnt[c + 1] - cnt[c];
        if (n > 14)
          for (Z q = cnt[c] + 12; q < (Z)cnt[c + 1]; q++)
            ps[q].x = -1;
        if (d < -.85f && d > -RB && n < 4) {
          if (nearcar(i, j, k) && sdc(i + .5f, j + .5f, k + .5f) < .9f)
            continue;
          for (int m = n; m < 8; m++) {
            R x = i + g.u(), y = j + g.u(), z = k + g.u();
            if (phic(phn, x, y, z) > -.6f)
              continue;
            V a = vel(u, v, w, x, y, z);
            N.push_back(P{x, y, z, a.x, a.y, a.z});
          }
        }
      }
  }
  compact();
  for (auto &q : np)
    ps.insert(ps.end(), q.begin(), q.end());
  for (auto &q : nd)
    dr.insert(dr.end(), q.begin(), q.end());
}
static void drops(D dt) {
  R c = dt / h;
  Z M = (Z)arg("maxdrops", 9e6);
  int T = omp_get_max_threads();
  std::vector<std::vector<Drop>> o(T);
#pragma omp parallel for schedule(static)
  for (Z n = 0; n < dr.size(); n++) {
    Drop d = dr[n];
    Rng g(stepn, n & 0xffffffff, 5);
    d.age += dt;
    R W = (WL - oy) / h;
    bool in =
        d.x > .5f && d.x < nx - .5f && d.z > .5f && d.z < nz - .5f && d.y > .5f && d.y < ny - 1;
    if (d.r > 0) {
      V a = in ? vel(u, v, w, d.x, d.y, d.z) * .45f : V{0, 0, 0};
      R q = len({d.u - a.x, d.v - a.y, d.w - a.z}), kd = 4.2e-4f / (2 * d.r) * q * dt;
      R s = 1 / (1 + kd);
      d.u = (d.u + kd * a.x) * s;
      d.v = (d.v + kd * a.y - G * dt) * s;
      d.w = (d.w + kd * a.z) * s;
      d.x += c * d.u;
      d.y += c * d.v;
      d.z += c * d.w;
      R p = in ? phic(phn, d.x, d.y, d.z) : d.y - W;
      if (d.x < 0) {
        if (d.y < (QT - oy) / h)
          continue;
      } else if (p < -.1f) {
        if (!in || d.r < .0009f || g.u() < .55f)
          continue;
        d.r = -d.r;
        d.age = 0;
      }
      if (in && nearcar(d.x, d.y, d.z) && sdc(d.x, d.y, d.z) < 0)
        continue;
      if (d.age > 6)
        continue;
    } else {
      if (!in)
        continue;
      R p = phic(phn, d.x, d.y, d.z);
      V a = vel(u, v, w, d.x, d.y, d.z);
      d.u = a.x;
      d.v = a.y + (p < -.5f ? .28f : 0);
      d.w = a.z;
      d.x += c * d.u;
      d.y += c * d.v;
      d.z += c * d.w;
      p = phic(phn, d.x, d.y, d.z);
      if (p > -.1f)
        d.y -= clamp(p + .1f, 0, 1.5f);
      if (p > 3)
        continue;
      if (g.u() < dt / 3.2f)
        continue;
    }
    o[omp_get_thread_num()].push_back(d);
  }
  Z s = 0;
  for (auto &q : o)
    s += q.size();
  dr.clear();
  dr.reserve(s);
  if (s <= M)
    for (auto &q : o)
      dr.insert(dr.end(), q.begin(), q.end());
  else {
    R keep = (R)M / s;
    Rng g(stepn, 3, 9);
    for (auto &q : o)
      for (auto &d : q)
        if (g.u() < keep)
          dr.push_back(d);
  }
}
// bubbles dragged down where the surface folds and tears: white water under the splash
static void aerate(D dt) {
  R k = arg("foam", 1.);
  int T = omp_get_max_threads();
  std::vector<std::vector<Drop>> o(T);
#pragma omp parallel for schedule(dynamic, 1)
  for (int z = 0; z < nz; z++) {
    Rng g(stepn, z, 31);
    for (Z n = ks[z]; n < ks[z + 1] && n < ps.size(); n++) {
      const P &p = ps[n];
      R d = phic(phn, p.x, p.y, p.z);
      if (d < -2.6f || d > -.2f)
        continue;
      V a = vel(uo, vo, wo, p.x, p.y, p.z);
      R q = len({p.u - a.x, p.v - a.y, p.w - a.z}), s = len({p.u, p.v, p.w});
      R e = clamp((q - .45f) / 2.5f, 0, 1) * clamp((s - .8f) / 5.f, 0, 1);
      if (g.u() < e * k * dt * 22)
        o[omp_get_thread_num()].push_back(Drop{p.x + g.u() - .5f, p.y + g.u() - .5f,
                                               p.z + g.u() - .5f, 0, 0, 0,
                                               -(.0008f + .0035f * g.u() * g.u()), 0});
    }
  }
  for (auto &q : o)
    dr.insert(dr.end(), q.begin(), q.end());
}
// ---------------------------------------------------------------- output
template <class T_> static void wr(FILE *f, const std::vector<T_> &a) {
  fwrite(a.data(), sizeof(T_), a.size(), f);
}
static void output(const char *dir, int fr) {
  static F zw, zx, zy, zz, rf, af;
  for (F *a : {&zw, &zx, &zy, &zz, &af}) {
    a->resize(phn.size());
    fill(*a, 0);
  }
  rf.resize(phn.size());
  fill(rf, BIG);
  sortp();
  for (int col = 0; col < 2; col++) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int b = col; b < (nz + 5) / 6; b += 2)
      for (Z n = ks[6 * b]; n < ks[std::min(nz, 6 * b + 6)]; n++) {
        const P &p = ps[n];
        if (phic(phn, p.x, p.y, p.z) < -3.2f)
          continue;
        int i = (int)p.x, j = (int)p.y, k = (int)p.z;
        for (int c = -2; c < 3; c++)
          for (int d = -2; d < 3; d++)
            for (int e = -2; e < 3; e++) {
              int a = i + e, B = j + d, C = k + c;
              if (a < 0 || B < 0 || C < 0 || a >= nx || B >= ny || C >= nz)
                continue;
              R X = p.x - a - .5f, Y = p.y - B - .5f, Q_ = p.z - C - .5f,
                q = (X * X + Y * Y + Q_ * Q_) / (2.15f * 2.15f);
              if (q >= 1)
                continue;
              q = (1 - q) * (1 - q) * (1 - q);
              Z o = I(a, B, C);
              zw[o] += q;
              zx[o] += q * X;
              zy[o] += q * Y;
              zz[o] += q * Q_;
            }
      }
  }
  ROWS(k, j, i) {
    Z o = I(i, j, k);
    if (zw[o] > 1e-5f) {
      R s = 1 / zw[o];
      R d = sqrtf(zx[o] * zx[o] + zy[o] * zy[o] + zz[o] * zz[o]) * s - .78f;
      rf[o] = std::min(d, BIG);
    }
    if (phn[o] < -1.6f)
      rf[o] = std::min(rf[o], phn[o] + .6f);
  }
  for (int it = 0; it < (int)arg("smooth", 2); it++) {
    static F t;
    t.resize(rf.size());
    for (int ax = 0; ax < 3; ax++) {
      Z s = ax == 0 ? 1 : ax == 1 ? sx : sx * sy;
      ROWS(k, j, i) {
        Z o = I(i, j, k);
        bool ok = ax == 0   ? (i > 0 && i + 1 < nx)
                  : ax == 1 ? (j > 0 && j + 1 < ny)
                            : (k > 0 && k + 1 < nz);
        R m = clamp(rf[o], -3, 3);
        t[o] = ok ? .5f * m + .25f * (clamp(rf[o - s], -3, 3) + clamp(rf[o + s], -3, 3)) : m;
      }
      ROWS(k, j, i) rf[I(i, j, k)] = t[I(i, j, k)];
    }
  }
  if (hascar)
    PAR for (int k = bz0; k < bz1; k++) for (int j = by0; j < by1; j++) for (int i = bx0; i < bx1;
                                                                             i++) {
      R s = sdc(i + .5f, j + .5f, k + .5f);
      if (s < 0) {
        R &a = rf[I(i, j, k)];
        a = std::max(a, -s - .6f);
      }
    }
  // foam density, blurred over a couple of cells
  for (auto &d : dr)
    if (d.r < 0) {
      int i = (int)d.x, j = (int)d.y, k = (int)d.z;
      if (i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz)
        af[I(i, j, k)] += 1e5f * d.r * d.r;
    } // mm^2 scale cross section
  for (int it = 0; it < 2; it++) {
    static F t;
    t.resize(af.size());
    for (int ax = 0; ax < 3; ax++) {
      Z s = ax == 0 ? 1 : ax == 1 ? sx : sx * sy;
      ROWS(k, j, i) {
        Z o = I(i, j, k);
        bool ok = ax == 0   ? (i > 0 && i + 1 < nx)
                  : ax == 1 ? (j > 0 && j + 1 < ny)
                            : (k > 0 && k + 1 < nz);
        t[o] = ok ? .5f * af[o] + .25f * (af[o - s] + af[o + s]) : af[o];
      }
      ROWS(k, j, i) af[I(i, j, k)] = t[I(i, j, k)];
    }
  }
  // surface nets
  std::vector<int> id(phn.size(), -1);
  std::vector<std::vector<R>> vb(nz);
  std::vector<int> base(nz + 1, 0);
  PAR for (int k = 0; k < nz - 1; k++) for (int j = 0; j < std::min(ny - 1, JT);
                                            j++) for (int i = std::max(0, ra[rw(j, k)] - 1);
                                                      i < std::min(nx - 1, rb[rw(j, k)] + 1); i++) {
    Z o = I(i, j, k);
    R c[8];
    int m = 0;
    for (int q = 0; q < 8; q++) {
      c[q] = rf[o + (q & 1) + ((q >> 1) & 1) * sx + (q >> 2) * sx * sy];
      m |= (c[q] < 0) << q;
    }
    if (m == 0 || m == 255)
      continue;
    static const int E[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                 {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    R X = 0, Y = 0, Q_ = 0;
    int n = 0;
    for (auto &e : E) {
      R a = c[e[0]], b = c[e[1]];
      if ((a < 0) == (b < 0))
        continue;
      R t = a / (a - b);
      X += lerp(e[0] & 1, e[1] & 1, t);
      Y += lerp(e[0] >> 1 & 1, e[1] >> 1 & 1, t);
      Q_ += lerp(e[0] >> 2, e[1] >> 2, t);
      n++;
    }
    X = i + .5f + X / n;
    Y = j + .5f + Y / n;
    Q_ = k + .5f + Q_ / n;
    V g{phic(rf, X + .6f, Y, Q_) - phic(rf, X - .6f, Y, Q_),
        phic(rf, X, Y + .6f, Q_) - phic(rf, X, Y - .6f, Q_),
        phic(rf, X, Y, Q_ + .6f) - phic(rf, X, Y, Q_ - .6f)};
    R l = std::max(1e-6f, len(g));
    V a = vel(u, v, w, X, Y, Q_);
    R fo = 0;
    for (int d = 0; d < 4; d++)
      fo += phic(af, X, Y - .3f - d * 1.f, Q_);
    id[o] = vb[k].size() / 10;
    V W = W3(X, Y, Q_);
    for (R q : {W.x, W.y, W.z, g.x / l, g.y / l, g.z / l, a.x, a.y, a.z, fo})
      vb[k].push_back(q);
  }
  for (int k = 0; k < nz; k++)
    base[k + 1] = base[k] + vb[k].size() / 10;
  std::vector<std::vector<uint32_t>> tb(nz);
  PAR for (int k = 0; k < nz - 1; k++) for (int j = 0; j < std::min(ny - 1, JT);
                                            j++) for (int i = std::max(0, ra[rw(j, k)] - 1);
                                                      i < std::min(nx - 1, rb[rw(j, k)] + 1); i++) {
    Z o = I(i, j, k);
    if (id[o] < 0)
      continue;
    auto q = [&](Z a, int ka, Z b, int kb, Z c, int kc, Z d, int kd, bool f) {
      if (id[a] < 0 || id[b] < 0 || id[c] < 0 || id[d] < 0)
        return;
      uint32_t A = base[ka] + id[a], B = base[kb] + id[b], C = base[kc] + id[c],
               D_ = base[kd] + id[d];
      if (f)
        for (uint32_t t : {A, B, C, A, C, D_})
          tb[k].push_back(t);
      else
        for (uint32_t t : {A, C, B, A, D_, C})
          tb[k].push_back(t);
    };
    Z X = 1, Y = sx, Q_ = sx * sy;
    bool s = rf[o] < 0;
    if (j && k && (rf[o + X] < 0) != s)
      q(o, k, o - Y, k, o - Y - Q_, k - 1, o - Q_, k - 1, !s);
    if (i && k && (rf[o + Y] < 0) != s)
      q(o, k, o - Q_, k - 1, o - X - Q_, k - 1, o - X, k, !s);
    if (i && j && (rf[o + Q_] < 0) != s)
      q(o, k, o - X, k, o - X - Y, k, o - Y, k, !s);
  }
  int nv = base[nz], nt = 0, na = 0, nf = 0;
  for (auto &t : tb)
    nt += t.size() / 3;
  std::vector<R> sp, fm;
  for (auto &d : dr) {
    V W = W3(d.x, d.y, d.z);
    if (d.r > 0) {
      for (R q : {W.x, W.y, W.z, d.u, d.v, d.w, d.r})
        sp.push_back(q);
      na++;
    } else {
      for (R q : {W.x, W.y, W.z, -d.r})
        fm.push_back(q);
      nf++;
    }
  }
  char fn[512];
  snprintf(fn, sizeof fn, "%s/w%04d.bin", dir, fr);
  std::string tmp = std::string(fn) + ".tmp";
  FILE *f = fopen(tmp.c_str(), "wb");
  int hd[6] = {0x534e4c50, nv, nt, na, nf, 0};
  fwrite(hd, 4, 6, f);
  D c[14] = {tnow,     car.X[0],  car.X[1],  car.X[2],  car.q[0], car.q[1], car.q[2],
             car.q[3], car.Vv[0], car.Vv[1], car.Vv[2], car.W[0], car.W[1], car.W[2]};
  fwrite(c, 8, 14, f);
  for (auto &q : vb)
    wr(f, q);
  for (auto &q : tb)
    wr(f, q);
  wr(f, sp);
  wr(f, fm);
  fclose(f);
  rename(tmp.c_str(), fn);
}
// ---------------------------------------------------------------- water taken in by the car, its weight and the bed
struct Lump {
  V at;
  D cap, tau, m;
};
static std::vector<Lump> lumps = {{{0, -.05f, 1.45f}, 420, .45, 0},
                                  {{0, -.05f, -1.85f}, 260, .8, 0},
                                  {{.35f, -.2f, -.1f}, 900, 9., 0},
                                  {{-.35f, -.2f, -.1f}, 900, 9., 0}};
static D m0, I00[3];
static void bodyforces(D dt) {
  D Mx = m0, F_[3] = {0, -m0 * G, 0}, T_[3] = {0, 0, 0}, II[3] = {I00[0], I00[1], I00[2]};
  for (auto &l : lumps) {
    V r = car.dir(l.at), p{(R)(car.X[0] + r.x), (R)(car.X[1] + r.y), (R)(car.X[2] + r.z)};
    R x = (p.x - ox) / h, y = (p.y - oy) / h, z = (p.z - oz) / h;
    R lv = (WL - p.y);
    bool wet = lv > 0; // still level is good enough for how deep it sits
    (void)x;
    (void)y;
    (void)z;
    if (wet)
      l.m += (l.cap - l.m) * dt / l.tau * clamp(lv / .5f, 0, 1);
    Mx += l.m;
    F_[1] -= l.m * G;
    T_[0] += -r.z * (-l.m * G) * -1 * -1;
    T_[2] += r.x * (-l.m * G);
    II[0] += l.m * (l.at.y * l.at.y + l.at.z * l.at.z);
    II[1] += l.m * (l.at.x * l.at.x + l.at.z * l.at.z);
    II[2] += l.m * (l.at.x * l.at.x + l.at.y * l.at.y);
  }
  D old = car.m;
  car.m = Mx;
  for (int a = 0; a < 3; a++) {
    car.I0[a] = II[a];
    car.Vv[a] *= old / Mx;
  } // the water comes in at rest
  // bed: springs under the four wheels and the ends
  static const V pt_[8] = {{.75f, -.5f, 1.38f},   {-.75f, -.5f, 1.38f}, {.75f, -.5f, -1.38f},
                           {-.75f, -.5f, -1.38f}, {.7f, -.15f, 2.2f},   {-.7f, -.15f, 2.2f},
                           {.7f, -.15f, -2.4f},   {-.7f, -.15f, -2.4f}};
  R by = arg("heap", -3.75);
  for (auto &q : pt_) {
    V r = car.dir(q), p{(R)(car.X[0] + r.x), (R)(car.X[1] + r.y), (R)(car.X[2] + r.z)};
    R d = by - p.y;
    if (d <= 0)
      continue;
    V U = car.at(p);
    R N = std::max(0.f, 60000 * d - 9000 * U.y);
    V f{-N * .5f * clamp(U.x, -1, 1), N, -N * .5f * clamp(U.z, -1, 1)};
    V t = cross(r, f);
    F_[0] += f.x;
    F_[1] += f.y;
    F_[2] += f.z;
    T_[0] += t.x;
    T_[1] += t.y;
    T_[2] += t.z;
  }
  D K[9];
  car.inv(K, car.I0);
  for (int a = 0; a < 3; a++) {
    car.Vv[a] += dt * F_[a] / car.m;
    D s = 0;
    for (int b = 0; b < 3; b++)
      s += K[3 * a + b] * T_[b];
    car.W[a] += dt * s;
  }
}
static void movecar(D dt) {
  if (!hascar)
    return;
  for (int a = 0; a < 3; a++)
    car.X[a] += dt * car.Vv[a];
  D *q = car.q, x = q[0], y = q[1], z = q[2], s = q[3], a = car.W[0] * dt / 2,
    b = car.W[1] * dt / 2, c = car.W[2] * dt / 2;
  q[0] += a * s + b * z - c * y;
  q[1] += b * s + c * x - a * z;
  q[2] += c * s + a * y - b * x;
  q[3] += -a * x - b * y - c * z;
  car.rot();
}
// ---------------------------------------------------------------- small debris: points that drag the water along
struct Pt {
  R t, x, y, z, u, v, w, a;
};
static std::vector<Pt> pn;
static void debris(D t0, D t1) {
  for (auto &q : pn) {
    if (q.t < t0 || q.t >= t1)
      continue;
    R x = (q.x - ox) / h, y = (q.y - oy) / h, z = (q.z - oz) / h;
    if (x < 1 || y < 1 || z < 1 || x > nx - 2 || y > ny - 2 || z > nz - 2)
      continue;
    R f = phic(phi, x, y, z);
    if (f > .6f)
      continue;
    V a = vel(u, v, w, x, y, z);
    V d{q.u - a.x, q.v - a.y, q.w - a.z};
    R s = len(d), k = clamp(.5f * 1.2f * q.a * s * (R)(1. / 240) / (h * h * h) * 8, 0, .85f);
    auto sp = [&](F &A, R X, R Y, R Q_, R g) {
      int i = (int)X, j = (int)Y, c = (int)Q_;
      X -= i;
      Y -= j;
      Q_ -= c;
      for (int m = 0; m < 8; m++) {
        R W = ((m & 1) ? X : 1 - X) * ((m & 2) ? Y : 1 - Y) * ((m & 4) ? Q_ : 1 - Q_);
        A[I(i + (m & 1), j + (m >> 1 & 1), c + (m >> 2))] += W * g * k;
      }
    };
    sp(u, x, y - .5f, z - .5f, d.x);
    sp(v, x - .5f, y, z - .5f, d.y);
    sp(w, x - .5f, y - .5f, z, d.z);
    if (f > -1.2f && s > 2) {
      Rng g(stepn, (uint32_t)(&q - &pn[0]), 13);
      P p{x, y + .4f, z, q.u * .35f, -q.v * (.25f + .5f * g.u()), q.w * .35f};
      if (g.u() < .35f)
        burst(dr, p, g, 4, .7f);
    }
  }
}
int main(int c, char **a) {
  for (int i = 1; i < c; i++) {
    char *e = strchr(a[i], '=');
    if (e)
      par[std::string(a[i], e - a[i])] = atof(e + 1);
  }
  std::string hullf, carf, dir = "out", pf;
  for (int i = 1; i < c; i++) {
    std::string s = a[i];
    if (s.rfind("hull=", 0) == 0)
      hullf = s.substr(5);
    if (s.rfind("car=", 0) == 0)
      carf = s.substr(4);
    if (s.rfind("dir=", 0) == 0)
      dir = s.substr(4);
    if (s.rfind("debris=", 0) == 0)
      pf = s.substr(7);
  }
  h = arg("h", .08);
  WL = arg("wl", -2.2);
  QT = arg("qt", .02);
  BED = arg("bed", -4.55);
  ox = arg("x0", 0);
  oy = BED;
  oz = arg("z0", -18.5);
  nx = lround(arg("lx", 17) / h);
  ny = lround(arg("ly", 8.6) / h);
  nz = lround(arg("lz", 22) / h);
  sx = nx + 1;
  sy = ny + 1;
  sz = nz + 1;
  NN = sx * sy * sz;
  for (F *f : {&u,  &v,   &w,   &un,  &vn, &wn, &uw, &vw, &ww, &uo, &vo,
               &wo, &phi, &phn, &pha, &ua, &va, &wa, &au, &av, &aw})
    f->assign(NN, 0);
  fu.assign(NN, 0);
  fv.assign(NN, 0);
  fw.assign(NN, 0);
  cnt.assign((Z)nx * ny * nz + 1, 0);
  ra.assign(ny * nz, 0);
  rb.assign(ny * nz, 0);
  mgsetup();
  for (F *f : {&pr, &rr, &pp, &ap})
    f->assign(L[0].dg.size(), 0);
  if (!hullf.empty()) {
    FILE *f = fopen(hullf.c_str(), "rb");
    float q[4];
    if (!f || fread(hull.n, 4, 3, f) != 3 || fread(q, 4, 4, f) != 4)
      return 2;
    hull.h = q[0];
    hull.o = {q[1], q[2], q[3]};
    hull.d.resize((Z)hull.n[0] * hull.n[1] * hull.n[2]);
    if (fread(hull.d.data(), 4, hull.d.size(), f) != hull.d.size())
      return 2;
    fclose(f);
    f = fopen(carf.c_str(), "r");
    D *p[] = {car.X,     car.X + 1, car.X + 2,  car.q,      car.q + 1, car.q + 2,
              car.q + 3, car.Vv,    car.Vv + 1, car.Vv + 2, car.W,     car.W + 1,
              car.W + 2, &car.m,    car.I0,     car.I0 + 1, car.I0 + 2};
    for (D *x : p)
      if (!f || fscanf(f, "%lf", x) != 1)
        return 3;
    fclose(f);
    car.rot();
    m0 = car.m;
    for (int i = 0; i < 3; i++)
      I00[i] = car.I0[i];
  } else
    hascar = false;
  if (!pf.empty()) {
    FILE *f = fopen(pf.c_str(), "rb");
    if (f) {
      Pt q;
      while (fread(&q, sizeof q, 1, f) == 1)
        pn.push_back(q);
      fclose(f);
    }
  }
  fill(phi, BIG);
  PAR for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++)
      phi[I(i, j, k)] = clamp((oy + (j + .5f) * h - WL) / h, -BIG, BIG);
  for (int k = 0; k < nz; k++) {
    Rng g(9, k);
    for (int j = 0; j < ny; j++) {
      R f = (oy + (j + .5f) * h - WL) / h;
      if (f > .6f || f < -RB)
        continue;
      for (int i = 0; i < nx; i++)
        for (int m = 0; m < 8; m++) {
          P p{i + ((m & 1) + g.u()) * .5f,
              j + ((m >> 1 & 1) + g.u()) * .5f,
              k + ((m >> 2) + g.u()) * .5f,
              0,
              0,
              0};
          if (oy + p.y * h < WL - .35f * h)
            ps.push_back(p);
        }
    }
  }
  phn = phi;
  sortp();
  rows(9);
  carbox();
  D T = arg("t", 1), od = arg("dt", 1. / 96), next = 0, wall = omp_get_wtime();
  int fr = 0;
  D cfl = arg("cfl", 3.);
  D vol0 = 0;
  printf("grid %d %d %d = %.1f M cells, %zu particles, %d threads\n", nx, ny, nz, NN / 1e6,
         ps.size(), omp_get_max_threads());
  walls();
  output(dir.c_str(), fr++);
  next = od;
  while (tnow < T - 1e-9) {
    D ta = omp_get_wtime();
    R m = hascar ? len({(R)car.Vv[0], (R)car.Vv[1], (R)car.Vv[2]}) : 0;
#pragma omp parallel for reduction(max : m)
    for (Z i = 0; i < ps.size(); i++)
      m = std::max(m, std::max(fabsf(ps[i].u), std::max(fabsf(ps[i].v), fabsf(ps[i].w))));
    D dt = std::min(cfl * h / std::max(m, 1.f), arg("dtmax", 1. / 120));
    bool out = false;
    if (tnow + dt * 1.0001 >= next) {
      dt = next - tnow;
      out = true;
    } else if (tnow + 2 * dt > next)
      dt = (next - tnow) / 2;
    advect(dt);
    D t1 = omp_get_wtime();
    movecar(dt);
    carbox();
    compact();
    if (hascar) {
#pragma omp parallel for schedule(static, 4096)
      for (Z i = 0; i < ps.size(); i++)
        if (nearcar(ps[i].x, ps[i].y, ps[i].z)) {
          offcar(ps[i]);
          if (!domain(ps[i].x, ps[i].y, ps[i].z))
            ps[i].x = -1;
        }
      compact();
    }
    sortp();
    p2g();
    combine();
    rows(9);
    blend();
    walls();
    D t2 = omp_get_wtime();
    uo = u;
    vo = v;
    wo = w;
    PAR for (int k = 0; k < nz; k++) for (int j = 0; j <= JT; j++) for (int i = 0; i < nx; i++)
        v[I(i, j, k)] -= G * dt;
    debris(tnow, tnow + dt);
    if (hascar)
      bodyforces(dt);
    // sponge along the open sides of the basin
    {
      R s = arg("sponge", 2.) / h;
      PAR for (int k = 0; k < nz; k++) for (int j = 0; j < JT; j++) for (int i = 0; i < nx; i++) {
        R d = std::min(nx - i - .5f, std::min(k + .5f, nz - k - .5f));
        if (d < s) {
          R q = 1 - (1 - d / s) * (1 - d / s) * std::min(1., 6 * dt);
          Z o = I(i, j, k);
          u[o] *= q;
          v[o] *= q;
          w[o] *= q;
        }
      }
    }
    project(dt);
    D t3 = omp_get_wtime();
    extrap(9);
    phi.swap(phn);
    phn = phi;
    g2p(dt);
    D t4 = omp_get_wtime();
    if (ks.size())
      aerate(dt);
    drops(dt);
    tnow += dt;
    stepn++;
    if (out) {
      output(dir.c_str(), fr++);
      next += od;
    }
    D t5 = omp_get_wtime();
    D vol = 0;
    Z nb = 0;
#pragma omp parallel for reduction(+ : vol, nb)
    for (int k = 0; k < nz; k++)
      for (int j = 0; j < JT; j++)
        for (int i = ra[rw(j, k)]; i < rb[rw(j, k)]; i++) {
          R f = phi[I(i, j, k)];
          vol += clamp(.5f - f, 0, 1);
          nb += f < 0 && f > -RB;
        }
    vol *= h * h * h;
    if (!vol0)
      vol0 = vol;
    VC = clamp((vol - vol0) / (.25 * std::max(nb, (Z)1) * h * h), -.05, .05);
    printf("%4d t=%.4f dt=%.4f vmax %.1f it %d rel %.1e p %.2fM drops %.2fM vol %+.2f%% car (%.2f "
           "%.2f %.2f) v (%.1f %.1f %.1f) w (%.2f %.2f %.2f) m %.0f | adv %.2f p2g %.2f prs %.2f "
           "g2p %.2f out %.2f | %.0fs\n",
           stepn, tnow, dt, m, its, rel, ps.size() / 1e6, dr.size() / 1e6, 100 * (vol / vol0 - 1),
           car.X[0], car.X[1], car.X[2], car.Vv[0], car.Vv[1], car.Vv[2], car.W[0], car.W[1],
           car.W[2], car.m, t1 - ta, t2 - t1, t3 - t2, t4 - t3, t5 - t4, omp_get_wtime() - wall);
    fflush(stdout);
  }
}
