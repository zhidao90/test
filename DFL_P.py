import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln

def make_vpml(velocity, nxx, nzz, nx, nz, du, dd, dl, dr):
    vpml = np.zeros((nzz, nxx))

    vpml[:du, dl:dl + nx] = velocity[0]

    vpml[du + nz:, dl:dl + nx] = velocity[-1]

    vpml[du:du + nz, :dl] = velocity[:, 0:1]

    vpml[du:du + nz, dl + nx:] = velocity[:, -1:]

    vpml[du:du + nz, dl:dl + nx] = velocity

    vpml[:du, :dl] = velocity[0, 0]
    vpml[:du, dl + nx:] = velocity[0, -1]
    vpml[du + nz:, :dl] = velocity[-1, 0]
    vpml[du + nz:, dl + nx:] = velocity[-1, -1]

    return vpml


def make_att(nzz, nxx, nx, nz, dl, dr, du, dd, init_a):
    att = np.zeros((nzz, nxx))


    iz = np.arange(du)
    att_u = init_a * (1 - np.cos(np.pi * (du - iz) / (2 * du)))
    att[:du, dl:dl + nx] = att_u[:, None]


    iz = np.arange(dd)
    att_d = init_a * (1 - np.cos(np.pi * iz / (2 * dd)))
    att[du + nz:, dl:dl + nx] = att_d[:, None]


    ix = np.arange(dl)
    att_l = init_a * (1 - np.cos(np.pi * (dl - ix) / (2 * dl)))
    att[du:du + nz, :dl] = att_l[None, :]


    ix = np.arange(dr)
    att_r = init_a * (1 - np.cos(np.pi * ix / (2 * dr)))
    att[du:du + nz, dl + nx:] = att_r[None, :]


    att[:du, :dl] = att_u[:, None] + att_l[None, :]
    att[:du, dl + nx:] = att_u[:, None] + att_r[None, :]
    att[du + nz:, :dl] = att_d[:, None] + att_l[None, :]
    att[du + nz:, dl + nx:] = att_d[:, None] + att_r[None, :]

    return att

def make_ricker(wave_length, dt, fm):
    pi = np.pi
    for i in range(wave_length):
        temp = (pi * fm * (i * dt - 1 / fm)) ** 2.0
        wavelet[i] = (1.0 - 2.0 * temp) * np.exp(-temp)
    return wavelet


def spatial_derivative_fft(u, kx, kz):
    nz, nx = u.shape

    u_fft = np.fft.fft2(u)

    du_dx_fft = 1j * kx * u_fft
    du_dz_fft = 1j * kz * u_fft

    du_dx = np.fft.ifft2(du_dx_fft).real
    du_dz = np.fft.ifft2(du_dz_fft).real
    return du_dx, du_dz

def calculate_wavenumber(nx, nz, dx, dz):


    dkx = 2 * np.pi / (nx * dx)
    dkz = 2 * np.pi / (nz * dz)


    kx_values = np.fft.fftfreq(nx, d=dx) * 2 * np.pi
    kz_values = np.fft.fftfreq(nz, d=dz) * 2 * np.pi


    kx, kz = np.meshgrid(kx_values, kz_values, indexing='xy')


    k = np.sqrt(kx ** 2 + kz ** 2)


    k[k == 0] = 1e-6

    return kx, kz, k

def gradient(p2_c, kx, kz, k):
    u2_xc = -((1j * kx) / k) * p2_c
    u2_zc = -((1j * kz) / k) * p2_c
    return u2_xc, u2_zc

def pseudo(u, kx, kz):
    Fu_x = 1j * kx * u
    Fu_z = 1j * kz * u
    return Fu_x, Fu_z

def right(Fxx_x, Fxz_z, Fxz_x, Fzz_z, density_d):

    wave_xc = (1 / density_d) * (Fxx_x + Fxz_z)
    wave_zc = (1 / density_d) * (Fxz_x + Fzz_z)

    return wave_xc, wave_zc


def right_1(density_d, d11, d1_ifft, d12, F1, d13, d2_ifft, d14, d3_ifft, d15, F1_t,
            d51, dz1_ifft, d52, Fz_z, d53, dz2_ifft, d54, dz3_ifft, d55, Fz_zt,
            dx1_ifft, Fx_x, dx2_ifft, dx3_ifft, Fx_xt, d21_ifft, F2, d22_ifft, d23_ifft, F2_t):
    Fxx_temp=np.zeros_like(F1)
    Fxz_temp=np.zeros_like(F1)
    Fzz_temp =np.zeros_like(F1)

    # safe_exp = lambda x: np.exp(np.clip(x, -100, 100))

    term1 = (d11 * d1_ifft.real + d12 * F1 + d13 * d2_ifft.real + d14 * d3_ifft.real + d15 * F1_t)
    # term1 = np.nan_to_num(term1 * safe_exp(-np.abs(term1) / 1e10))

    term2 = (d51 * dz1_ifft.real + d52 * Fz_z + d53 * dz2_ifft.real + d54 * dz3_ifft.real + d55 * Fz_zt)
    # term2 = np.nan_to_num(term2 * safe_exp(-np.abs(term2) / 1e10))

    term3 = (d51 * dx1_ifft.real + d52 * Fx_x + d53 * dx2_ifft.real + d54 * dx3_ifft.real + d55 * Fx_xt)
    # term3 = np.nan_to_num(term3 * safe_exp(-np.abs(term3) / 1e10))

    term4 = (d51 * d21_ifft.real + d52 * F2 + d53 * d22_ifft.real + d54 * d23_ifft.real + d55 * F2_t)
    # term4 = np.nan_to_num(term4 * safe_exp(-np.abs(term4) / 1e10))



    Fxx_temp = density_d * (term1 - 2 * term2)


    Fzz_temp = density_d * (term1 - 2 * term3)


    Fxz_temp = density_d * term4

    return Fxx_temp, Fzz_temp, Fxz_temp

def right_tan(density_d, d11, d1_ifft, d12, F1, d13, d2_ifft, d14, d3_ifft, d15, F1_t,
            d51, dz1_ifft, d52, Fz_z, d53, dz2_ifft, d54, dz3_ifft, d55, Fz_zt,
            dx1_ifft, Fx_x, dx2_ifft, dx3_ifft, Fx_xt, d21_ifft, F2, d22_ifft, d23_ifft, F2_t):
    Fxx_temp=np.zeros_like(F1)
    Fxz_temp=np.zeros_like(F1)
    Fzz_temp =np.zeros_like(F1)

    # safe_exp = lambda x: np.exp(np.clip(x, -100, 100))

    term1 = (d12 * F1)
    # term1 = np.nan_to_num(term1 * safe_exp(-np.abs(term1) / 1e10))

    term2 = (d52 * Fz_z)
    # term2 = np.nan_to_num(term2 * safe_exp(-np.abs(term2) / 1e10))

    term3 = (d52 * Fx_x)
    # term3 = np.nan_to_num(term3 * safe_exp(-np.abs(term3) / 1e10))

    term4 = (d52 * F2)
    # term4 = np.nan_to_num(term4 * safe_exp(-np.abs(term4) / 1e10))


    Fxx_temp = density_d * (term1 - 2 * term2)


    Fzz_temp = density_d * (term1 - 2 * term3)


    Fxz_temp = density_d * term4

    return Fxx_temp, Fzz_temp, Fxz_temp

def right_loss(density_d, d11, d1_ifft, d12, F1, d13, d2_ifft, d14, d3_ifft, d15, F1_t,
            d51, dz1_ifft, d52, Fz_z, d53, dz2_ifft, d54, dz3_ifft, d55, Fz_zt,
            dx1_ifft, Fx_x, dx2_ifft, dx3_ifft, Fx_xt, d21_ifft, F2, d22_ifft, d23_ifft, F2_t):
    Fxx_temp=np.zeros_like(F1)
    Fxz_temp=np.zeros_like(F1)
    Fzz_temp =np.zeros_like(F1)

    # safe_exp = lambda x: np.exp(np.clip(x, -100, 100))

    term1 = (d12 * F1 + d14 * d3_ifft.real + d15 * F1_t)
    # term1 = np.nan_to_num(term1 * safe_exp(-np.abs(term1) / 1e10))

    term2 = (d52 * Fz_z + d54 * dz3_ifft.real + d55 * Fz_zt)
    # term2 = np.nan_to_num(term2 * safe_exp(-np.abs(term2) / 1e10))

    term3 = (d52 * Fx_x + d54 * dx3_ifft.real + d55 * Fx_xt)
    # term3 = np.nan_to_num(term3 * safe_exp(-np.abs(term3) / 1e10))

    term4 = (d52 * F2 + d54 * d23_ifft.real + d55 * F2_t)
    # term4 = np.nan_to_num(term4 * safe_exp(-np.abs(term4) / 1e10))


    Fxx_temp = density_d * (term1 - 2 * term2)


    Fzz_temp = density_d * (term1 - 2 * term3)


    Fxz_temp = density_d * term4

    return Fxx_temp, Fzz_temp, Fxz_temp

def right_dis(density_d, d11, d1_ifft, d12, F1, d13, d2_ifft, d14, d3_ifft, d15, F1_t,
            d51, dz1_ifft, d52, Fz_z, d53, dz2_ifft, d54, dz3_ifft, d55, Fz_zt,
            dx1_ifft, Fx_x, dx2_ifft, dx3_ifft, Fx_xt, d21_ifft, F2, d22_ifft, d23_ifft, F2_t):
    Fxx_temp=np.zeros_like(F1)
    Fxz_temp=np.zeros_like(F1)
    Fzz_temp =np.zeros_like(F1)

    # safe_exp = lambda x: np.exp(np.clip(x, -100, 100))

    term1 = (d11 * d1_ifft.real + d12 * F1 + d13 * d2_ifft.real)
    # term1 = np.nan_to_num(term1 * safe_exp(-np.abs(term1) / 1e10))

    term2 = (d51 * dz1_ifft.real + d52 * Fz_z + d53 * dz2_ifft.real)
    # term2 = np.nan_to_num(term2 * safe_exp(-np.abs(term2) / 1e10))

    term3 = (d51 * dx1_ifft.real + d52 * Fx_x + d53 * dx2_ifft.real)
    # term3 = np.nan_to_num(term3 * safe_exp(-np.abs(term3) / 1e10))

    term4 = (d51 * d21_ifft.real + d52 * F2 + d53 * d22_ifft.real)
    # term4 = np.nan_to_num(term4 * safe_exp(-np.abs(term4) / 1e10))



    Fxx_temp = density_d * (term1 - 2 * term2)


    Fzz_temp = density_d * (term1 - 2 * term3)


    Fxz_temp = density_d * term4

    return Fxx_temp, Fzz_temp, Fxz_temp

def divergence(wave_xc, wave_zc, kx, kz, k):
    wave_xzc = ((1j * kx) / k) * wave_xc + ((1j * kz) / k) * wave_zc
    return wave_xzc

def add_source_ro(ricker_2d, ricker, sx, sz, it, L, U):
    ricker_2d[sz + U, sx + L] = ricker_2d[sz + U, sx + L] + ricker[it]

    return ricker_2d

# 延拓
def extrapolate_pure(p3, p2, p1, wave_xzc1, ricker, dt, att, nx, nz):
    p3[:] = ((2 - dt ** 2 * att[:] ** 2) * p2[:] + (dt * att[:] - 1) * p1[:] + dt * dt * (wave_xzc1[:] + ricker[:])) / (
                1 + dt * att[:])


def extrapolate_pure1(p3, p2, p1, wave_xzc1, dt, att, nx, nz):
    p3[:] = ((2 - dt ** 2 * att[:] ** 2) * p2[:] + (dt * att[:] - 1) * p1[:] + dt * dt * wave_xzc1[:]) / (
                1 + dt * att[:])



nx = 300
nz = 300
sx = nx // 2
sz = nz // 2
dx = 10
dz = 10
dt = 0.001
fm = 25
w = 10
lt = 800
wave_length = 200
du = dd = dl = dr = 50
nxx, nzz = nx + dl + dr, nz + du + dd

wavelet = np.zeros(wave_length)
wavelet = make_ricker(wave_length, dt, fm)

Qp = 20
Qs = 20
fm1 = 2 * np.pi * w


gama11 = np.arctan(1.0 / Qp) / np.pi
gama55 = np.arctan(1.0 / Qs) / np.pi

vpp = np.full((nz, nx), 2000.0)
density = np.full((nz, nx), 1200.0)
vss = np.full((nz, nx), 1176.5)


u2_x = np.zeros((nzz, nxx))
u2_z = np.zeros((nzz, nxx))
ricker_2d = np.zeros((nzz, nxx), dtype=np.float64)
p1 = np.zeros((nzz, nxx))
p1_z = np.zeros((nzz, nxx))
p3 = np.zeros((nzz, nxx))
p3_z = np.zeros((nzz, nxx))
p2 = np.zeros((nzz, nxx), dtype=np.float64)

kx,kz,k = calculate_wavenumber(nxx, nzz, dx, dz)
att = make_att(nzz, nxx, nx, nz, dl, dr, du, dd, 100)
vp = make_vpml(vpp, nxx, nzz, nx, nz, du, dd, dl, dr)
vs = make_vpml(vss, nxx, nzz, nx, nz, du, dd, dl, dr)
density_d = make_vpml(density, nxx, nzz, nx, nz, du, dd, dl, dr)
c11b = vp * np.cos(np.pi * gama11 / 2)
c22b = vs * np.cos(np.pi * gama55 / 2)
d11 = -1 * gama11 * c11b * fm1
d51 = -1 * gama55 * c22b * fm1
d12 = c11b ** 2
d52 = c22b ** 2
d13 = gama11 * (c11b ** 3) * (1.0 / fm1)
d53 = gama55 * (c22b ** 3) * (1.0 / fm1)
d14 = np.pi * gama11 * c11b
d54 = np.pi * gama55 * c22b
d15 = np.pi * gama11 ** 2 * c11b ** 2 * (1.0 / fm1)
d55 = np.pi * gama55 ** 2 * c22b ** 2 * (1.0 / fm1)
new_data = np.zeros((nzz, nxx))
F1_prev = 0.0
Fz_z_prev = 0.0
Fx_x_prev = 0.0
F2_prev = 0.0

for it in range(lt):
    print("======enter_it:{}=======".format(it))

    p2_fft = np.fft.fft2(p2)
    u2_xc, u2_zc = gradient(p2_fft, kx, kz, k)
    u2_x = np.fft.ifft2(u2_xc).real
    u2_z = np.fft.ifft2(u2_zc).real


    Fx_x, Fx_z = spatial_derivative_fft(u2_x, kx, kz)
    Fz_x, Fz_z = spatial_derivative_fft(u2_z, kx, kz)

    F1 = Fx_x + Fz_z
    F2 = Fz_x + Fx_z

    F1_t = (F1 - F1_prev) / dt
    Fz_zt = (Fz_z - Fz_z_prev) / dt
    Fx_xt = (Fx_x - Fx_x_prev) / dt
    F2_t = (F2 - F2_prev) / dt

    F1_fft = np.fft.fft2(F1)
    F1_t_fft = np.fft.fft2(F1_t)
    Fz_z_fft = np.fft.fft2(Fz_z)
    Fz_zt_fft = np.fft.fft2(Fz_zt)
    Fx_x_fft = np.fft.fft2(Fx_x)
    Fx_xt_fft = np.fft.fft2(Fx_xt)
    F2_fft = np.fft.fft2(F2)
    F2_t_fft = np.fft.fft2(F2_t)

    d1 = k ** -1 * F1_fft
    d2 = k ** 1 * F1_fft
    d3 = k ** -1 * F1_t_fft

    dz1 = k ** -1 * Fz_z_fft
    dz2 = k ** 1 * Fz_z_fft
    dz3 = k ** -1 * Fz_zt_fft

    dx1 = k ** -1 * Fx_x_fft
    dx2 = k ** 1 * Fx_x_fft
    dx3 = k ** -1 * Fx_xt_fft

    d21 = k ** -1 * F2_fft
    d22 = k ** 1 * F2_fft
    d23 = k ** -1 * F2_t_fft

    d1_ifft = np.fft.ifft2(d1).real
    d2_ifft = np.fft.ifft2(d2).real
    d3_ifft = np.fft.ifft2(d3).real

    dz1_ifft = np.fft.ifft2(dz1).real
    dz2_ifft = np.fft.ifft2(dz2).real
    dz3_ifft = np.fft.ifft2(dz3).real

    dx1_ifft = np.fft.ifft2(dx1).real
    dx2_ifft = np.fft.ifft2(dx2).real
    dx3_ifft = np.fft.ifft2(dx3).real

    d21_ifft = np.fft.ifft2(d21).real
    d22_ifft = np.fft.ifft2(d22).real
    d23_ifft = np.fft.ifft2(d23).real


    Fxx, Fzz, Fxz = right_1(density_d, d11, d1_ifft, d12, F1, d13, d2_ifft, d14, d3_ifft, d15, F1_t,
            d51, dz1_ifft, d52, Fz_z, d53, dz2_ifft, d54, dz3_ifft, d55, Fz_zt,
            dx1_ifft, Fx_x, dx2_ifft, dx3_ifft, Fx_xt, d21_ifft, F2, d22_ifft, d23_ifft, F2_t)     # 组合

    Fxx_x, Fxx_z = spatial_derivative_fft(Fxx, kx, kz)
    Fzz_x, Fzz_z = spatial_derivative_fft(Fzz, kx, kz)
    Fxz_x, Fxz_z = spatial_derivative_fft(Fxz, kx, kz)

    wave_xc, wave_zc = right(Fxx_x, Fxz_z, Fxz_x, Fzz_z, density_d)   # ux对时间的二阶导数

    wave_xc_fft = np.fft.fft2(wave_xc)
    wave_zc_fft = np.fft.fft2(wave_zc)
    wave_xzc = divergence(wave_xc_fft, wave_zc_fft, kx, kz, k)
    wave_xzc_ifft = np.fft.ifft2(wave_xzc).real


    if it < wave_length:
        ricker_2d[:] = 0
        new_data[:] = 0
        ricker_2d = add_source_ro(ricker_2d, wavelet, sx, sz, it, dl, du)
        data = ricker_2d
        derivative_z = np.gradient(data, dz, axis=0)
        new_data += derivative_z
        new_data = new_data
        ricker_c = np.fft.fft2(new_data)
        ricker_2c = ((1j * kz) / k) * ricker_c
        ricker_c_ifft = (1 / density_d) * np.fft.ifft2(ricker_2c).real



    extrapolate_pure(p3, p2, p1, wave_xzc_ifft, ricker_c_ifft, dt, att, nxx, nzz)
    F1_prev = F1
    Fz_z_prev = Fz_z
    Fx_x_prev = Fx_x
    F2_prev = F2

    p1 = p2.copy()
    p2 = p3.copy()

    wf = p3[du:du + nz, dl:dl + nx]

    if it == 600:

        plt.imshow(wf,cmap='gray')
        plt.show()