"""CUDA kernels (compiled at run time by CuPy).  Cell loops gather over a cell->face table, so there are no
atomics and results are reproducible.  cface[e] >= 0: face index, this cell is the face's owner;
cface[e] < 0: ~cface[e] is the face index, this cell is the face's neighbour.  Faces >= nIF are boundary faces."""
import cupy as cp

_SRC = r'''
#define SMALLV 1e-15
#define CELL int c = blockIdx.x*blockDim.x + threadIdx.x; if (c >= nC) return;
#define FACE int f = blockIdx.x*blockDim.x + threadIdx.x; if (f >= nIF) return;
static __device__ __forceinline__ double clamp01(double x){ return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }

extern "C" __global__ void k_div(const int* cptr, const int* cface, const double* flux, double* out, int nC){
  CELL; double s = 0.0;
  for (int e = cptr[c]; e < cptr[c+1]; e++){ int ff = cface[e]; if (ff >= 0) s += flux[ff]; else s -= flux[~ff]; }
  out[c] = s; }

extern "C" __global__ void k_sum_int(const int* cptr, const int* cface, const double* fv, double* out, int nC, int nIF){
  CELL; double s = 0.0;
  for (int e = cptr[c]; e < cptr[c+1]; e++){ int ff = cface[e]; int f = ff >= 0 ? ff : ~ff; if (f < nIF) s += fv[f]; }
  out[c] = s; }

extern "C" __global__ void k_grad(const int* cptr, const int* cface, const int* own, const int* nei, const double* w,
    const double* Sf, const double* V, const double* psi, int ps, int po, const double* psib, int bs, int bo,
    double* out, int os, int oo, int ostep, int nC, int nIF){
  CELL; double g0 = 0, g1 = 0, g2 = 0; double pc = psi[(size_t)c*ps + po];
  for (int e = cptr[c]; e < cptr[c+1]; e++){
    int ff = cface[e]; int isown = ff >= 0; int f = isown ? ff : ~ff; double pf, sg;
    if (f < nIF){ double wf = w[f];
      if (isown){ pf = wf*pc + (1.0 - wf)*psi[(size_t)nei[f]*ps + po]; sg = 1.0; }
      else      { pf = wf*psi[(size_t)own[f]*ps + po] + (1.0 - wf)*pc; sg = -1.0; } }
    else { pf = psib[(size_t)(f - nIF)*bs + bo]; sg = 1.0; }
    pf *= sg; const double* S = Sf + 3*(size_t)f;
    g0 += S[0]*pf; g1 += S[1]*pf; g2 += S[2]*pf; }
  double rv = 1.0/V[c]; double* o = out + (size_t)c*os + oo;
  o[0] = g0*rv; o[ostep] = g1*rv; o[2*ostep] = g2*rv; }

extern "C" __global__ void k_limit(const int* cptr, const int* cface, const int* own, const int* nei,
    const double* Cf, const double* C, const double* psi, int ps, int po, const double* psib, int bs, int bo,
    double* out, int os, int oo, int ostep, int nC, int nIF){
  CELL; double pc = psi[(size_t)c*ps + po]; double mx = pc, mn = pc;
  for (int e = cptr[c]; e < cptr[c+1]; e++){
    int ff = cface[e]; int isown = ff >= 0; int f = isown ? ff : ~ff;
    double v = f < nIF ? psi[(size_t)(isown ? nei[f] : own[f])*ps + po] : psib[(size_t)(f - nIF)*bs + bo];
    mx = fmax(mx, v); mn = fmin(mn, v); }
  mx -= pc; mn -= pc;
  double* o = out + (size_t)c*os + oo; double g0 = o[0], g1 = o[ostep], g2 = o[2*ostep];
  const double* Cc = C + 3*(size_t)c; double lim = 1.0;
  for (int e = cptr[c]; e < cptr[c+1]; e++){
    int ff = cface[e]; int f = ff >= 0 ? ff : ~ff; const double* F = Cf + 3*(size_t)f;
    double ext = (F[0]-Cc[0])*g0 + (F[1]-Cc[1])*g1 + (F[2]-Cc[2])*g2;
    if (ext > mx) lim = fmin(lim, mx/ext); else if (ext < mn) lim = fmin(lim, mn/ext); }
  o[0] = g0*lim; o[ostep] = g1*lim; o[2*ostep] = g2*lim; }

extern "C" __global__ void k_coeffs(const int* own, const int* nei, const double* w, const double* magSf, const double* ndc,
    const double* phi, const double* gamma, double* lower, double* upper, int nIF){
  FACE; double wf = w[f]; double gf = (wf*gamma[own[f]] + (1.0 - wf)*gamma[nei[f]])*magSf[f]*ndc[f]; double ph = phi[f];
  lower[f] = -fmax(ph, 0.0) - gf; upper[f] = fmin(ph, 0.0) - gf; }

extern "C" __global__ void k_diag(const int* cptr, const int* cface, const double* lower, const double* upper,
    const double* phi, double* diag, double* sumoff, double* rowsum, double* divphi, int nC, int nIF){
  CELL; double d = 0, so = 0, rs = 0, dv = 0;
  for (int e = cptr[c]; e < cptr[c+1]; e++){
    int ff = cface[e]; int isown = ff >= 0; int f = isown ? ff : ~ff;
    dv += isown ? phi[f] : -phi[f];
    if (f < nIF){ if (isown){ d -= lower[f]; so += fabs(upper[f]); rs += upper[f]; }
                  else      { d -= upper[f]; so += fabs(lower[f]); rs += lower[f]; } } }
  diag[c] = d - dv; sumoff[c] = so; rowsum[c] = rs; divphi[c] = dv; }

extern "C" __global__ void k_momsrc(const int* cptr, const int* cface, const int* own, const int* nei, const double* w,
    const double* ndc, const double* Sf, const double* magSf, const float* corrVec, const double* Cf, const double* C,
    const double* phi, const double* U, const double* gU, const double* nuEff, double* S, double coef, int upw,
    int nC, int nIF){
  CELL; double a0 = 0, a1 = 0, a2 = 0;
  for (int e = cptr[c]; e < cptr[c+1]; e++){
    int ff = cface[e]; int isown = ff >= 0; int f = isown ? ff : ~ff; if (f >= nIF) continue;
    int io = own[f], in = nei[f]; double sg = isown ? 1.0 : -1.0; double wf = w[f], ph = phi[f];
    const double* Uo = U + 3*(size_t)io; const double* Un = U + 3*(size_t)in;
    const double* Go = gU + 9*(size_t)io; const double* Gn = gU + 9*(size_t)in;
    double dU[3] = {Un[0]-Uo[0], Un[1]-Uo[1], Un[2]-Uo[2]};
    double corr[3] = {0.0, 0.0, 0.0};
    if (!(upw & 1)){
      int pos = ph >= 0.0; int up = pos ? io : in; const double* Gu = pos ? Go : Gn;
      const double* F = Cf + 3*(size_t)f; const double* Cu = C + 3*(size_t)up;
      double d0 = F[0]-Cu[0], d1 = F[1]-Cu[1], d2 = F[2]-Cu[2];
      for (int j = 0; j < 3; j++) corr[j] = d0*Gu[j] + d1*Gu[3+j] + d2*Gu[6+j];
      double mf = pos ? (1.0 - wf) : -wf;
      double sc = corr[0]*corr[0] + corr[1]*corr[1] + corr[2]*corr[2];
      double mc = mf*(corr[0]*dU[0] + corr[1]*dU[1] + corr[2]*dU[2]);
      double fac = 1.0;
      if (sc > 0.0){ if (mc < 0.0) fac = 0.0; else if (sc > mc) fac = mc/(sc + 1e-300); }
      corr[0] *= fac; corr[1] *= fac; corr[2] *= fac; }
    double G[9]; for (int k = 0; k < 9; k++) G[k] = wf*Go[k] + (1.0 - wf)*Gn[k];
    double nuf = wf*nuEff[io] + (1.0 - wf)*nuEff[in]; double ms = magSf[f];
    const float* cv = corrVec + 3*(size_t)f; const double* Sv = Sf + 3*(size_t)f;
    // the stress term interpolates the PRODUCT nuEff*gradU (as fvc::div of the volTensorField does)
    double nuo = nuEff[io], nun = nuEff[in]; double GP[9];
    for (int k = 0; k < 9; k++) GP[k] = wf*nuo*Go[k] + (1.0 - wf)*nun*Gn[k];
    double tr = GP[0] + GP[4] + GP[8];
    double acc[3], cj[3];
    for (int j = 0; j < 3; j++) cj[j] = cv[0]*G[j] + cv[1]*G[3+j] + cv[2]*G[6+j];
    if (coef < 1.0){   // limitedSnGrad<vector>: ONE limiter per face from the vector magnitudes
      double msn = ndc[f]*sqrt(dU[0]*dU[0] + dU[1]*dU[1] + dU[2]*dU[2]);
      double mcr = sqrt(cj[0]*cj[0] + cj[1]*cj[1] + cj[2]*cj[2]);
      double lim = fmin(coef*msn/((1.0 - coef)*mcr + SMALLV), 1.0);
      if (upw & 8){ for (int j = 0; j < 3; j++) cj[j] *= fmin(coef*ndc[f]*fabs(dU[j])/((1.0 - coef)*fabs(cj[j]) + SMALLV), 1.0); }   // test: per component
      else { cj[0] *= lim; cj[1] *= lim; cj[2] *= lim; } }
    for (int j = 0; j < 3; j++){
      double st = Sv[0]*GP[3*j] + Sv[1]*GP[3*j+1] + Sv[2]*GP[3*j+2] - (2.0/3.0)*tr*Sv[j];
      acc[j] = sg*(-ph*corr[j] + ((upw & 2) ? 0.0 : nuf*ms*cj[j]) + ((upw & 4) ? 0.0 : st)); }
    a0 += acc[0]; a1 += acc[1]; a2 += acc[2]; }
  double* o = S + 3*(size_t)c; o[0] = a0; o[1] = a1; o[2] = a2; }

// y = A x (mode 0), y = b - A x (mode 1), y = offdiag(A) x (mode 2);  A = diag + lower/upper (LDU)
extern "C" __global__ void k_spmv(const int* cptr, const int* cface, const int* own, const int* nei,
    const double* diag, const double* lower, const double* upper, const double* x, const double* b, double* y,
    int mode, int nC, int nIF){
  CELL; double s = mode == 2 ? 0.0 : diag[c]*x[c];
  for (int e = cptr[c]; e < cptr[c+1]; e++){
    int ff = cface[e]; int isown = ff >= 0; int f = isown ? ff : ~ff; if (f >= nIF) continue;
    s += isown ? upper[f]*x[nei[f]] : lower[f]*x[own[f]]; }
  y[c] = mode == 1 ? b[c] - s : s; }

extern "C" __global__ void k_pflux(const int* own, const int* nei, const double* w, const double* ndc, const double* Sf,
    const double* magSf, const float* corrVec, const double* HbyA, const double* rAU, const double* rAtU,
    const double* p, const double* gp, double* phiH, double* poff, double coef, int nIF){
  FACE; int o = own[f], n = nei[f]; double wf = w[f], w1 = 1.0 - wf; double ms = magSf[f];
  const double* S = Sf + 3*(size_t)f; const double* Ho = HbyA + 3*(size_t)o; const double* Hn = HbyA + 3*(size_t)n;
  double ph = S[0]*(wf*Ho[0] + w1*Hn[0]) + S[1]*(wf*Ho[1] + w1*Hn[1]) + S[2]*(wf*Ho[2] + w1*Hn[2]);
  double drf = wf*(rAtU[o] - rAU[o]) + w1*(rAtU[n] - rAU[n]);
  const float* cv = corrVec + 3*(size_t)f; const double* go = gp + 3*(size_t)o; const double* gn = gp + 3*(size_t)n;
  double corr = cv[0]*(wf*go[0] + w1*gn[0]) + cv[1]*(wf*go[1] + w1*gn[1]) + cv[2]*(wf*go[2] + w1*gn[2]);
  double sn = ndc[f]*(p[n] - p[o]);
  if (coef < 1.0) corr *= clamp01(coef*fabs(sn)/((1.0 - coef)*fabs(corr) + SMALLV));
  phiH[f] = ph + drf*(sn + corr)*ms;
  poff[f] = (wf*rAtU[o] + w1*rAtU[n])*ms*ndc[f]; }

// explicit non-orthogonal flux  gamma_f |Sf| * limited(corrVec . grad(psi)_f)
extern "C" __global__ void k_fcorr(const int* own, const int* nei, const double* w, const double* ndc,
    const double* magSf, const float* corrVec, const double* gamma, const double* psi, const double* g,
    double* out, double coef, int nIF){
  FACE; int o = own[f], n = nei[f]; double wf = w[f], w1 = 1.0 - wf;
  const float* cv = corrVec + 3*(size_t)f; const double* go = g + 3*(size_t)o; const double* gn = g + 3*(size_t)n;
  double corr = cv[0]*(wf*go[0] + w1*gn[0]) + cv[1]*(wf*go[1] + w1*gn[1]) + cv[2]*(wf*go[2] + w1*gn[2]);
  if (coef < 1.0){ double sn = ndc[f]*(psi[n] - psi[o]); corr *= clamp01(coef*fabs(sn)/((1.0 - coef)*fabs(corr) + SMALLV)); }
  out[f] = (wf*gamma[o] + w1*gamma[n])*magSf[f]*corr; }

extern "C" __global__ void k_phiupd(const int* own, const int* nei, const double* phiH, const double* poff,
    const double* fcorr, const double* p, double* phi, int nIF){
  FACE; phi[f] = phiH[f] - (poff[f]*(p[nei[f]] - p[own[f]]) + fcorr[f]); }

// S2 = 2|symm(gradU)|^2 and GbyNu0 = gradU && dev(twoSymm(gradU))
extern "C" __global__ void k_strain(const double* gU, double* S2, double* GbyNu0, int nC){
  CELL; const double* G = gU + 9*(size_t)c; double ss = 0.0, gg = 0.0;
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++){ double sym = 0.5*(G[3*i+j] + G[3*j+i]); ss += sym*sym; gg += G[3*i+j]*2.0*sym; }
  double tr = G[0] + G[4] + G[8];
  S2[c] = 2.0*ss; GbyNu0[c] = gg - (2.0/3.0)*tr*tr; }
'''

_mod = cp.RawModule(code=_SRC, options=('--std=c++14',))
_names = ['k_div', 'k_sum_int', 'k_grad', 'k_limit', 'k_coeffs', 'k_diag', 'k_momsrc', 'k_spmv', 'k_pflux', 'k_fcorr',
          'k_phiupd', 'k_strain']
K = {n: _mod.get_function(n) for n in _names}
BLOCK = 256

def launch(name, n, args):
    K[name](((int(n) + BLOCK - 1) // BLOCK,), (BLOCK,), args)
