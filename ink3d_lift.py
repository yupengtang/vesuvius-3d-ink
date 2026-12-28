"""ink3d_lift.py: ink in one CT crop from a 2D surface ink reader, without any segmentation or mesh (3D Ink Detection Prize
setting: the crop's own voxels plus the umbilicus position at that z, nothing else).

Inside the crop: (1) sheet normals from the CT structure tensor; (2) a frame whose w axis is the mean normal pointing away
from the umbilicus (recto -> verso), v = -z made orthogonal to w, u = the reading direction seen from the recto side;
(3) a stack of height fields w = h_s(u, v), one every `step` voxels, each the weighted least-squares surface whose slope
follows the local normals (so it runs along the sheet it starts on); (4) 17 CT layers along the local normal around each
height field -> reader (argus-v3 or Reader v3, same network) -> p_s(u, v); (5) p is written back to the voxels between neighbouring height fields.
Lift(...)(crops, outward) : list of uint8 (D,H,W) crops and unit outward directions (z,y,x) -> float32 ink maps."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def gauss1d(s, dev):
    r = max(1, int(3 * s + 0.5)); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / s) ** 2); return k / k.sum()


def blur(v, s):                                                        # v (N,1,D,H,W)
    k = gauss1d(s, v.device); r = len(k) // 2
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]; sh[ax] = len(k); pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v


class M7:
    """scrollprize/surface_m7_nnunet (recto surface, allowed by the prize rules) on one crop: 192^3 windows, Gaussian blend."""
    def __init__(self, folder, dev):
        import json, pydoc
        pl = json.load(open(f"{folder}/plans.json")); c = pl["configurations"]["3d_fullres"]["architecture"]; kw = dict(c["arch_kwargs"])
        for k in c["_kw_requires_import"]:
            kw[k] = pydoc.locate(kw[k]) if kw[k] else None
        q = pl["foreground_intensity_properties_per_channel"]["0"]; self.ct = (q["percentile_00_5"], q["percentile_99_5"], q["mean"], q["std"])
        self.net = pydoc.locate(c["network_class_name"])(input_channels=1, num_classes=2, deep_supervision=False, **kw)
        sd = torch.load(f"{folder}/fold_0/checkpoint_best.pth", map_location="cpu", weights_only=False)["network_weights"]
        self.net.load_state_dict({k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}); self.net.to(dev).eval(); self.dev = dev
        g = torch.exp(-0.5 * ((torch.arange(192, device=dev) - 95.5) / 24) ** 2).clamp_min(1e-3); self.g = g[:, None, None] * g[None, :, None] * g[None, None]

    @torch.no_grad()
    def __call__(self, x):
        lo, hi, mu, sd = self.ct; y = (x.clamp(lo, hi) - mu) / sd; a = torch.zeros_like(x); w = torch.zeros_like(x); o = sorted({0, x.shape[0] - 192})
        st = [(i, j, k) for i in o for j in o for k in o]
        for n in range(0, len(st), 4):
            b = torch.stack([y[i:i + 192, j:j + 192, k:k + 192] for i, j, k in st[n:n + 4]])[:, None]
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                r = self.net(b)
            r = torch.softmax(r.float(), 1)[:, 1]
            for (i, j, k), t in zip(st[n:n + 4], r):
                a[i:i + 192, j:j + 192, k:k + 192] += t * self.g; w[i:i + 192, j:j + 192, k:k + 192] += self.g
        return a / w


def sheet_normals(x, sig_grad=1.0, sig_int=4.0, m7=None, mix=0.5):
    """x (D,H,W) float, returns normals (3,d,h,w) in zyx and confidence (d,h,w) on the grid of 4-voxel cells. With a surface
    probability map m7 its structure tensor is mixed in (both trace-normalised by their crop median)."""
    if m7 is not None:
        A = tensor_field(x, sig_grad, sig_int); B = tensor_field(m7 * 255, sig_grad, sig_int, x)
        nrm = lambda T: T / T.diagonal(dim1=-2, dim2=-1).sum(-1).flatten()[::7].float().quantile(0.75).clamp_min(1e-6)
        M = (1 - mix) * nrm(A) + mix * nrm(B)
    else:
        M = tensor_field(x, sig_grad, sig_int)
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1); M = M / (tr[..., None, None] + 1e-6)
    ev, vec = torch.linalg.eigh(M.cpu().double() if x.device.type in ("cpu", "mps") else M)      # Apple MPS has no float64
    n = vec[..., 2].float().to(x.device); ev = ev.float().to(x.device)
    conf = (ev[..., 2] - ev[..., 1]) * (tr > 0.02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)
    return n.permute(3, 0, 1, 2), conf


def tensor_field(x, sig_grad, sig_int, ref=None):
    ref = x if ref is None else ref
    v = F.avg_pool3d(blur(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)                           # gradients at the masked border are not sheets
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate"); n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [F.avg_pool3d(g[a] * g[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    J = [blur(j, sig_int / 4)[0, 0] for j in J]
    return torch.stack([torch.stack([J[0], J[3], J[4]], -1), torch.stack([J[3], J[1], J[5]], -1), torch.stack([J[4], J[5], J[2]], -1)], -2)


def robust_mad(x, valid):
    """x (N,K,H,W) float 0..255; villa's robust_mad per tile (clip to p1..p99, median, 1.4826 MAD) from the valid voxels;
    voxels outside the crop become 0 (= the median)."""
    out = torch.zeros_like(x)
    for i in range(x.shape[0]):
        q = x[i][valid[i]]
        if q.numel() < 2000:
            continue
        q = q[:: max(1, q.numel() // 400000)]
        lo, hi = torch.quantile(q, 0.01), torch.quantile(q, 0.99); q = q.clamp(lo, hi); med = q.median()
        mad = 1.4826 * (q - med).abs().median()
        out[i] = torch.where(valid[i], (x[i].clamp(lo, hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x[i]))
    return out


def fast_mad(x, valid, nb=2048):
    """robust_mad for the whole batch from one histogram (bins of 1/8 grey level)"""
    N = x.shape[0]; bw = 256 / nb; dev = x.device; idx = (x / bw).long().clamp(0, nb - 1) + nb * torch.arange(N, device=dev).view(-1, 1, 1, 1)
    hd = torch.device("cpu") if dev.type == "mps" else dev      # Apple MPS has no float64: the statistics of the histogram are done on the CPU
    h = torch.bincount(idx.flatten()[valid.flatten()], minlength=N * nb).view(N, nb).to(hd).double(); n = h.sum(1, keepdim=True); c = h.cumsum(1)

    def qt(f):
        t = f * n; i = torch.searchsorted(c, t).clamp(max=nb - 1); p = c.gather(1, i) - h.gather(1, i); return (i + ((t - p) / h.gather(1, i).clamp_min(1)).clamp(0, 1)) * bw
    lo, hi, med = qt(.01), qt(.99), qt(.5); d = (((torch.arange(nb, device=hd) + .5) * bw)[None] - med).abs(); o = d.argsort(1)
    i = torch.searchsorted(h.gather(1, o).cumsum(1), .5 * n).clamp(max=nb - 1); mad = 1.4826 * d.gather(1, o).gather(1, i)
    lo, hi, med, mad = (t.float().view(N, 1, 1, 1).to(dev) for t in (lo, hi, med, mad))
    y = torch.where(valid, (torch.minimum(torch.maximum(x, lo), hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x)); return y * (n.view(N, 1, 1, 1) >= 2000).to(dev)


class Lift:
    def __init__(self, ckpt, device="cuda", step=2, tile=384, grid=8, layers=17, batch=12, smooth=4.0, flip_w=False, mirror=False,
                 rot180=True, iters=8, lam=0.05, amp=True, m7="", snap=1.0, mix=0.5, sharp=0.0, sharp_win=8.0,
                 anch=1.0, smax=1e9, weigh=False, cg=60, fmad=False):
        from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state, select_inference_weights
        from vesuvius.ink_detection.models.model import make_model
        self.nets = []                                                  # one reader, or several (comma-separated): their probabilities are averaged
        for c in str(ckpt).split(","):
            ck = torch.load(c, map_location="cpu", weights_only=True); _, st = select_inference_weights(ck); cfg = ck.get("config")
            if isinstance(cfg, dict) and isinstance(cfg.get("loss"), dict) and "terms" in cfg["loss"]:      # training-only entry (Reader v4) that
                cfg["loss"] = {"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}                  # the stock config parser rejects
            net = make_model(config_from_checkpoint(ck)); load_model_state(net, st); self.nets.append(net.to(device).eval())
        self.net = self.nets[0]
        self.dev = torch.device(device); self.__dict__.update(step=step, tile=tile, grid=grid, layers=layers, batch=batch, smooth=smooth,
                                                              flip_w=flip_w, mirror=mirror, rot180=rot180, iters=iters, lam=lam, amp=amp, snap=snap, mix=mix,
                                                              sharp=sharp, sharp_win=sharp_win, anch=anch, smax=smax, weigh=weigh, cg=cg, fmad=fmad)
        self.valid = None
        self.surf = M7(m7, self.dev) if m7 else None

    def frame(self, n, conf, outward):
        T = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf); o = torch.tensor(outward, dtype=torch.float32, device=self.dev)
        w = torch.linalg.eigh(T.cpu().double())[1][:, 2].float().to(self.dev)
        w = w if (w @ o) >= 0 else -w
        z = torch.tensor([1.0, 0, 0], device=self.dev); v = -(z - (z @ w) * w); v = v / v.norm()      # image rows run down = -z
        # seen from the umbilicus along w: right = w x up (up = -v) for right-handed xyz; zyx components flip the sign of a cross product
        u = -torch.linalg.cross(w, -v); u = -u if self.mirror else u
        return u / u.norm(), v, w

    @torch.no_grad()
    def heights(self, n, conf, u, v, w, size, m7=None, snap=1.0, reach=6):
        """height fields on a (v,u) grid of pitch `grid`; returns h (S,G,G) and the local normals' tilt at them."""
        G = self.tile // self.grid; a = (torch.arange(G, device=self.dev) + 0.5) * self.grid - self.tile / 2
        R = 0.5 * size * math.sqrt(3); s = torch.arange(-R, R, self.step, device=self.dev)
        half = size / 2 - 0.5
        ext = half * w.abs().sum(); s = s[(s >= -ext) & (s <= ext) & (s.abs() <= self.smax)]; S = len(s)
        nw = torch.einsum("azyx,a->zyx", n, w); sg = torch.where(nw < 0, -1.0, 1.0); nw = (nw * sg).clamp_min(0.25)
        slope = torch.stack([-torch.einsum("azyx,a->zyx", n, u) * sg / nw, -torch.einsum("azyx,a->zyx", n, v) * sg / nw, torch.ones_like(nw)])
        fld = torch.cat([slope * conf, ])[None]                         # confidence-weighted slopes, weight in channel 2
        fld = blur(fld.transpose(0, 1), self.smooth / 4).transpose(0, 1)
        V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v                       # (G,G,3)

        def at(h):                                                      # (3,S,G,G) slope_u, slope_v, weight at the surfaces
            P = base[None] + h[..., None] * w; q = P / (size / 2)
            f = F.grid_sample(fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            return f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2]
        h = s[:, None, None].expand(S, G, G).clone(); c = G // 2; r2 = (U ** 2 + V ** 2); anchor = self.anch * torch.exp(-r2 / (2 * (2 * self.grid) ** 2))   # weak: it only fixes the free constant
        for it in range(self.iters):
            gu, gv, cw = at(h); cw = cw + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1]); wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
            bu = 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * self.grid; bv = 0.5 * (gv[:, 1:] + gv[:, :-1]) * self.grid

            def A(t):
                du = wu * (t[:, :, 1:] - t[:, :, :-1]); dv = wv * (t[:, 1:] - t[:, :-1]); o = (anchor + data) * t
                o = o - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
                # thin-plate term: keeps flat where the normals are missing
                for d in (1, 2):
                    k = t.narrow(d, 2, G - 2) - 2 * t.narrow(d, 1, G - 2) + t.narrow(d, 0, G - 2)
                    p = [0, 0, 0, 0]; i = 2 * (2 - d)
                    for off, m in ((0, 1.0), (1, -2.0), (2, 1.0)):
                        pp = list(p); pp[i] = off; pp[i + 1] = 2 - off; o = o + self.lam * m * F.pad(k, pp)
                return o
            data = torch.zeros_like(h); tgt = h
            if m7 is not None and it >= 2:                              # pull to the m7 ridge at the same phase as under the centre
                ds = torch.arange(-reach, reach + 1, device=self.dev).float(); P = base[None, None] + (h[None] + ds[:, None, None, None])[..., None] * w
                pr = F.grid_sample(m7[None, None], (P / (size / 2)).flip(-1).reshape(1, len(ds), S * G, G, 3), mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].view(len(ds), S, G, G)
                q = pr.clamp_min(0) ** 2; m = q.sum(0); off = (q * ds[:, None, None, None]).sum(0) / m.clamp_min(1e-3); have = (m > 0.3).float()
                c0 = slice(c - 1, c + 1); a0 = (off * have)[:, c0, c0].sum((1, 2)) / have[:, c0, c0].sum((1, 2)).clamp_min(1); ok = (have[:, c0, c0].sum((1, 2)) >= 2) & (a0.abs() < reach - 2)
                data = snap * 0.05 * have * ok[:, None, None].float() * ((off - a0[:, None, None]).abs() < 4); tgt = h + off - a0[:, None, None]
            b = anchor * s[:, None, None] + data * tgt; tu, tv = wu * bu, wv * bv
            b = b - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            x = h.clone(); r = b - A(x); p = r.clone(); rs = (r * r).sum((1, 2), keepdim=True)
            for _ in range(self.cg):
                Ap = A(p); al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap
                rn = (r * r).sum((1, 2), keepdim=True); p = r + rn / rs.clamp_min(1e-12) * p; rs = rn
            h = 0.3 * h + 0.7 * x if it < self.iters - 1 else x
        h = torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=self.dev)[:, None, None]      # surfaces may touch, never cross
        return s, h

    @torch.no_grad()
    def one(self, crop, outward, want=False):
        x = torch.as_tensor(crop, device=self.dev).float(); size = x.shape[0]; half = size / 2 - 0.5; T = self.tile
        m7 = self.surf(x) if self.surf else None
        n, conf = sheet_normals(x, m7=m7, mix=self.mix); u, v, w = self.frame(n, conf, outward); s, h = self.heights(n, conf, u, v, w, size, m7, self.snap); S = len(s)
        H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]                        # (S,T,T)
        a = torch.arange(T, device=self.dev) + 0.5 - T / 2; V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v
        gu = torch.gradient(H, dim=2)[0]; gv = torch.gradient(H, dim=1)[0]; nl = torch.sqrt(1 + gu ** 2 + gv ** 2)
        N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / nl[..., None]                               # unit normals (S,T,T,3)
        ks = torch.arange(self.layers, device=self.dev) - self.layers // 2; ks = -ks if self.flip_w else ks
        P = torch.zeros((S, T, T), device=self.dev); G = torch.zeros_like(P); occ = torch.zeros(S, device=self.dev); vol = x[None, None]
        for i in range(0, S, self.batch):
            c = base[None] + H[i:i + self.batch][..., None] * w; B = c.shape[0]
            q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N[i:i + self.batch][:, None]                                      # (B,K,T,T,3)
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(vol, (q / (size / 2)).flip(-1).view(1, B * self.layers, T, T, 3), mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            lay = lay.view(B, self.layers, T, T); ok = ins & (lay > 0); occ[i:i + B] = ok.float().mean((1, 2, 3))
            if not (occ[i:i + B] > 0.02).any():
                continue
            inp = (fast_mad if self.fmad else robust_mad)(lay, ok)[:, None]; p = 0; fl = [(3, 4)] if self.rot180 == "only" else [()] + ([(3, 4)] if self.rot180 else [])
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp and self.dev.type == "cuda"):
                for f in fl:
                    for net in self.nets:
                        o = net(torch.flip(inp, f) if f else inp); o = o["ink"] if isinstance(o, dict) else o
                        o = o[0] if isinstance(o, (list, tuple)) else o; o = torch.sigmoid(o.float()); o = o.reshape(B, T, T)
                        p = p + (torch.flip(o, [t - 2 for t in f]) if f else o)
            G[i:i + B] = (ok.float().mean(1) > 0.5).float(); P[i:i + B] = p / (len(fl) * len(self.nets)) * G[i:i + B]
        if self.sharp > 0:                                              # single-sheet localisation: along the stack, keep the ink on the
            k = max(1, int(round(self.sharp_win / self.step)))          # surface where the reader answers most strongly (soft non-maximum
            M = F.max_pool1d(P.permute(1, 2, 0).reshape(-1, 1, S), 2 * k + 1, 1, k).reshape(T, T, S).permute(2, 0, 1)   # suppression in the crop)
            P = P * (P / M.clamp_min(1e-3)) ** self.sharp
        # back to voxels: per (v,u) column, linear interpolation between neighbouring height fields
        wi = torch.arange(int(math.floor(float(s[0]))) - 2, int(math.ceil(float(s[-1]))) + 3, device=self.dev).float()
        Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous(); Pc = P.permute(1, 2, 0).reshape(-1, S)
        W = wi[None].expand(Hc.shape[0], -1).contiguous(); j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j); t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1)
        mixw = lambda A: A.gather(1, j - 1) * (1 - t) + A.gather(1, j) * t
        Rv = mixw(Pc)
        if self.weigh:                                                  # answers exist only between the first and the last surface, where most layers are inside
            inr = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float(); Rv = torch.stack([Rv * inr, mixw(G.permute(1, 2, 0).reshape(-1, S)) * inr])
        Rv = Rv.reshape(-1, T * T, len(wi)).transpose(1, 2).reshape(1, -1, len(wi), T, T)
        g = torch.arange(size, device=self.dev) - half; Z, Y, X = torch.meshgrid(g, g, g, indexing="ij"); Q = torch.stack([Z, Y, X], -1)
        cu, cv, cw = Q @ u, Q @ v, Q @ w
        co = torch.stack([cu / (T / 2), cv / (T / 2), 2 * (cw - wi[0] + 0.5) / len(wi) - 1], -1)[None]
        out = F.grid_sample(Rv, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        self.valid = out[1] if self.weigh else None; out = out[0] * (x > 0)      # blend: sum(window * out) / sum(window * valid)
        return (out, dict(u=u, v=v, w=w, s=s, h=h, H=H, P=P, conf=conf)) if want else out

    def __call__(self, crops, outwards):
        return np.stack([self.one(c, o).cpu().numpy() for c, o in zip(crops, outwards)])
