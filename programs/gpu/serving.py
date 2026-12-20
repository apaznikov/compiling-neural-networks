"""Serving a language model (chapter 18): decode with and without a KV cache, the cache's memory against its
formula, decode attention on a contiguous and on a paged cache, and static against continuous batching.

The model is a decoder whose layers have the shapes of chapter 1's model: d_model 4096, 32 query heads of
size 128, d_ff 11008 (a SiLU-gated MLP), with grouped-query attention (8 key-value heads, g = 4) and RMSNorm;
4 layers, fp16, random weights from a seeded generator. It has no rotary embedding and no projection to a
vocabulary (it returns hidden states): neither changes what is measured here. Prefill runs every layer on the
whole prompt with torch's scaled_dot_product_attention (causal); a decode step runs one token per sequence
and reads the KV cache with the Triton kernel below.

Tables (TSV on standard output):
- decode: batch 1, a decode step after `seq` tokens with the KV cache, against recomputing the whole
  sequence without it; prefill and decode tokens per second; the hidden states of the two paths compared.
- decode_batch: one decode step for batch 1 to 64 at 1024 cached tokens: time, tokens per second, and the
  bytes a step must read (weights once, plus every sequence's cache) over the time.
- kv_memory: bytes the allocator reports for a cache allocated at once, grown by concatenation as
  generate loops often do, and paged (blocks of 16 tokens on demand), against the formula
  2 x layers x kv_heads x head_dim x tokens x 2 bytes.
- fragmentation: a model, not a measurement: for seeded request lengths, the share of reserved KV memory
  that holds tokens when each request reserves the maximum length, against pages of 16, 32 and 64 tokens.
- decode_attention: the attention of one decode step alone, query heads 32, head size 128, for 8 and 32
  key-value heads: the Triton kernel on a contiguous cache and on a paged one (pages of 16 and 64 tokens, in
  shuffled order), and torch's SDPA after repeating the key-value heads; time, bytes of K and V, GB/s, and
  the largest difference to a float32 reference.
- batching: 64 requests with 128-token prompts and seeded output lengths, at most 16 at a time, on a paged
  cache: static batching (groups of 16 that run until their longest request ends) against continuous
  batching (a finished request's slot is refilled at the next step). Input tokens are fixed in advance
  (no sampling), so both runs compute the same sequences; the check compares every layer's attention output
  for each request's last token.

Every result is checked: attention against float32, the cached decode against the uncached one, continuous
against static batching. The program exits 3 if a check fails. --dry: see dryrun.py.
"""
import math
import random
import sys
import time

import dryrun
from dryrun import DEV, DRY
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import common
from common import row, table

FULL = dict(d=4096, heads=32, kv_heads=8, head_dim=128, ff=11008, layers=4, vocab=32000)
TOY = dict(d=256, heads=8, kv_heads=2, head_dim=32, ff=512, layers=2, vocab=512)
CFG = TOY if DRY else FULL
DT = torch.float16
FAIL = []


def check(ok, what):
    if not ok:
        FAIL.append(what)
        print(f'CHECK FAILED: {what}', file=sys.stderr)
    return 'ok' if ok else 'WRONG'


# ---------- decode attention: one query token per sequence against its cached keys and values ----------
@triton.jit
def decode_attn_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, lens_ptr, pm_ptr, pl_ptr, pa_ptr,
                       sm_scale, KVH, max_blocks, chunk,
                       s_qb, s_qh, s_kb, s_kh, s_kt,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
                       PAGED: tl.constexpr, SPLITS: tl.constexpr):
    # One program: one sequence, one key-value head and the G query heads that share it, over one chunk of
    # the sequence (split-K over the sequence, "flash decoding"). The G query rows are padded to GP = 16, the
    # smallest tile tl.dot takes, so the dot products run on the tensor cores; K and V are read once for all G.
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // KVH
    kvh = bh % KVH
    L = tl.load(lens_ptr + b)
    start = sp * chunk
    end = tl.minimum(start + chunk, L)
    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(q_ptr + b * s_qb + (kvh * G + offs_g)[:, None] * s_qh + offs_d[None, :],
                mask=offs_g[:, None] < G, other=0.0)
    m = tl.full([GP], float('-inf'), tl.float32)
    lsum = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for t0 in range(start, end, BLOCK_N):
        t = t0 + offs_n
        tmask = t < end
        if PAGED:
            # BLOCK_N is the page size: the page that holds tokens t0 .. t0 + BLOCK_N - 1
            blk = tl.load(bt_ptr + b * max_blocks + t0 // BLOCK_N).to(tl.int64)
            off = blk * s_kb + kvh * s_kh + offs_n[:, None] * s_kt + offs_d[None, :]
        else:
            off = b * s_kb + kvh * s_kh + t[:, None] * s_kt + offs_d[None, :]
        k = tl.load(k_ptr + off, mask=tmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm_scale
        s = tl.where(tmask[None, :], s, float('-inf'))
        m_new = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new[:, None])
        lsum = lsum * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + off, mask=tmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m = m_new
    o = (bh * SPLITS + sp) * GP + offs_g
    tl.store(pm_ptr + o, m)
    tl.store(pl_ptr + o, lsum)
    tl.store(pa_ptr + o[:, None] * D + offs_d[None, :], acc)


@triton.jit
def combine_kernel(pm_ptr, pl_ptr, pa_ptr, out_ptr, KVH, s_ob, s_oh,
                   G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr):
    # The partial results of the SPLITS chunks of one sequence and key-value head, combined with their maxima.
    bh = tl.program_id(0)
    b = bh // KVH
    kvh = bh % KVH
    offs_s = tl.arange(0, SPLITS)
    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    i2 = (bh * SPLITS + offs_s[:, None]) * GP + offs_g[None, :]
    m = tl.load(pm_ptr + i2)
    lsum = tl.load(pl_ptr + i2)
    mx = tl.max(m, 0)
    w = tl.exp(m - mx[None, :])
    tot = tl.sum(lsum * w, 0)
    a = tl.load(pa_ptr + i2[:, :, None] * D + offs_d[None, None, :])
    o = tl.sum(a * w[:, :, None], 0) / tot[:, None]
    tl.store(out_ptr + b * s_ob + (kvh * G + offs_g)[:, None] * s_oh + offs_d[None, :], o.to(tl.float16),
             mask=offs_g[:, None] < G)


SMS = 4 if DRY else torch.cuda.get_device_properties(0).multi_processor_count


def decode_attention(q, kc, vc, lens, max_len, paged=False, bt=None, block_n=64):
    """q [B, H, D] fp16; contiguous: kc, vc [B, KVH, Lmax, D]; paged: kc, vc [blocks, KVH, page, D] with block
    table bt [B, max_blocks] (block_n is then the page size). lens [B] int32. Returns [B, H, D] fp16."""
    B, H, D = q.shape
    KVH = kc.shape[1]
    G = H // KVH
    GP = max(16, triton.next_power_of_2(G))
    # enough programs to fill the SMs about four times over, no more chunks than tiles
    tiles = triton.cdiv(max_len, block_n)
    splits = 1
    while splits < 64 and B * KVH * splits < 4 * SMS and splits * 2 <= tiles:
        splits *= 2
    chunk = triton.cdiv(triton.cdiv(max_len, splits), block_n) * block_n
    pm = torch.empty(B * KVH * splits * GP, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    pa = torch.empty(B * KVH * splits * GP * D, device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    if bt is None:
        bt = lens  # unused when not paged
    decode_attn_kernel[(B * KVH, splits)](
        q, kc, vc, bt, lens, pm, pl, pa, 1.0 / math.sqrt(D), KVH, bt.shape[-1] if paged else 0, chunk,
        q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
        G=G, GP=GP, D=D, BLOCK_N=block_n, PAGED=paged, SPLITS=splits, num_warps=4)
    combine_kernel[(B * KVH,)](pm, pl, pa, out, KVH, out.stride(0), out.stride(1), G=G, GP=GP, D=D, SPLITS=splits,
                               num_warps=4)
    return out


def ref_attention(q, k, v, lens):
    """float32 reference: q [B, H, D], k, v [B, KVH, L, D] (contiguous), lens [B]."""
    B, H, D = q.shape
    G = H // k.shape[1]
    out = torch.empty(B, H, D, device=q.device, dtype=torch.float32)
    for b in range(B):
        n = int(lens[b])
        kk = k[b, :, :n].float().repeat_interleave(G, 0)
        vv = v[b, :, :n].float().repeat_interleave(G, 0)
        s = torch.einsum('hd,hnd->hn', q[b].float(), kk) / math.sqrt(D)
        out[b] = torch.einsum('hn,hnd->hd', torch.softmax(s, -1), vv)
    return out


# ---------- the model ----------
class Model:
    def __init__(self, cfg, seed=0):
        self.c = cfg
        g = torch.Generator(device=DEV).manual_seed(seed)
        d, H, KVH, hd, ff = cfg['d'], cfg['heads'], cfg['kv_heads'], cfg['head_dim'], cfg['ff']

        def w(*shape):
            return (torch.randn(*shape, generator=g, device=DEV, dtype=torch.float32) * 0.02).to(DT)
        self.emb = w(cfg['vocab'], d) * 50  # embeddings of size about 1, like a normalised residual stream
        self.layers = [dict(n1=torch.ones(d, device=DEV, dtype=DT), wq=w(d, H * hd), wk=w(d, KVH * hd),
                            wv=w(d, KVH * hd), wo=w(H * hd, d), n2=torch.ones(d, device=DEV, dtype=DT),
                            w1=w(d, ff), w3=w(d, ff), w2=w(ff, d)) for _ in range(cfg['layers'])]

    def weight_bytes(self):
        return sum(t.numel() * t.element_size() for L in self.layers for t in L.values())

    @staticmethod
    def rms(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(DT) * w

    def mlp(self, x, L):
        h = self.rms(x, L['n2'])
        return x + (F.silu(h @ L['w1']) * (h @ L['w3'])) @ L['w2']

    def prefill(self, tokens, trace=None):
        """tokens [B, T] -> hidden [B, T, d] and per layer K, V [B, KVH, T, hd]. trace: a list that receives
        each layer's attention output at the last position, [B, H * hd]."""
        c = self.c
        B, T = tokens.shape
        H, KVH, hd = c['heads'], c['kv_heads'], c['head_dim']
        x = self.emb[tokens]
        kv = []
        for L in self.layers:
            h = self.rms(x, L['n1'])
            q = (h @ L['wq']).view(B, T, H, hd).transpose(1, 2)
            k = (h @ L['wk']).view(B, T, KVH, hd).transpose(1, 2)
            v = (h @ L['wv']).view(B, T, KVH, hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k.repeat_interleave(H // KVH, 1), v.repeat_interleave(H // KVH, 1),
                                               is_causal=True)
            if trace is not None:
                trace.append(a[:, :, -1].reshape(B, H * hd))
            x = x + a.transpose(1, 2).reshape(B, T, H * hd) @ L['wo']
            x = self.mlp(x, L)
            kv.append((k, v))
        return x, kv

    def decode(self, tokens, cache, pos, trace=None):
        """One step: tokens [B], each sequence's position pos [B] (int32 tensor); writes K, V at pos into the
        cache and attends over pos + 1 tokens. Returns hidden [B, d]."""
        c = self.c
        B = tokens.shape[0]
        H, KVH, hd = c['heads'], c['kv_heads'], c['head_dim']
        x = self.emb[tokens]
        lens = pos + 1
        for i, L in enumerate(self.layers):
            h = self.rms(x, L['n1'])
            q = (h @ L['wq']).view(B, H, hd)
            cache.write(i, (h @ L['wk']).view(B, KVH, hd), (h @ L['wv']).view(B, KVH, hd), pos)
            a = cache.attend(i, q, lens)
            if trace is not None:
                trace.append(a.reshape(B, H * hd))
            x = x + a.reshape(B, H * hd) @ L['wo']
            x = self.mlp(x, L)
        return x


class Contiguous:
    """K and V of every layer in one [B, KVH, max_len, hd] tensor each, allocated at once."""
    def __init__(self, cfg, B, max_len):
        shape = (B, cfg['kv_heads'], max_len, cfg['head_dim'])
        self.k = [torch.zeros(shape, device=DEV, dtype=DT) for _ in range(cfg['layers'])]
        self.v = [torch.zeros(shape, device=DEV, dtype=DT) for _ in range(cfg['layers'])]
        self.max_seen = 0

    def fill(self, kv):
        for i, (k, v) in enumerate(kv):
            T = k.shape[2]
            self.k[i][:, :, :T] = k
            self.v[i][:, :, :T] = v

    def write(self, i, k, v, pos):
        b = torch.arange(k.shape[0], device=k.device)
        self.k[i][b, :, pos.long()] = k
        self.v[i][b, :, pos.long()] = v

    def attend(self, i, q, lens):
        return decode_attention(q, self.k[i], self.v[i], lens, self.k[i].shape[2])


class Paged:
    """K and V in a pool of pages of `page` tokens; each sequence has a list of pages (its block table)."""
    def __init__(self, cfg, num_blocks, page=16):
        shape = (num_blocks, cfg['kv_heads'], page, cfg['head_dim'])
        self.k = [torch.zeros(shape, device=DEV, dtype=DT) for _ in range(cfg['layers'])]
        self.v = [torch.zeros(shape, device=DEV, dtype=DT) for _ in range(cfg['layers'])]
        self.page = page
        self.free = list(range(num_blocks - 1, -1, -1))
        self.tables = {}  # sequence id -> pages
        self.bt = None
        self.max_len = 0

    def ensure(self, sid, n_tokens):
        t = self.tables.setdefault(sid, [])
        while len(t) * self.page < n_tokens:
            t.append(self.free.pop())

    def release(self, sid):
        self.free.extend(reversed(self.tables.pop(sid)))

    def bind(self, sids, lens):
        """The batch of the next steps: its block table on the device."""
        width = max(len(self.tables[s]) for s in sids)
        self.bt = torch.tensor([self.tables[s] + [0] * (width - len(self.tables[s])) for s in sids],
                               dtype=torch.int32, device=DEV)
        self.max_len = max(lens)

    def fill(self, sids, kv):
        """K, V of a prefill of len(sids) sequences of T tokens into their pages."""
        T = kv[0][0].shape[2]
        tpos = torch.arange(T, device=DEV)
        blk = torch.tensor([[self.tables[s][t // self.page] for t in range(T)] for s in sids], device=DEV)
        off = (tpos % self.page).expand(len(sids), T)
        for i, (k, v) in enumerate(kv):
            self.k[i][blk, :, off] = k.permute(0, 2, 1, 3)
            self.v[i][blk, :, off] = v.permute(0, 2, 1, 3)

    def write(self, i, k, v, pos):
        b = torch.arange(k.shape[0], device=k.device)
        p = pos.long()
        blk = self.bt[b, p // self.page].long()
        self.k[i][blk, :, p % self.page] = k
        self.v[i][blk, :, p % self.page] = v

    def attend(self, i, q, lens):
        return decode_attention(q, self.k[i], self.v[i], lens, self.max_len, paged=True, bt=self.bt,
                                block_n=self.page)


def kv_bytes_per_token(c):
    return 2 * c['layers'] * c['kv_heads'] * c['head_dim'] * 2


# ---------- experiments ----------
def exp_decode_attention():
    H, D = 32, 128
    if DRY:
        H, D = 8, 32
    table('decode_attention', ['layout', 'kv_heads', 'batch', 'seq', 'status', 'time_us', 'kv_mib', 'gb_per_s',
                               'max_abs_diff'])
    seqs = [64, 128] if DRY else [1024, 4096, 16384]
    batches = [1, 2] if DRY else [1, 8, 32]
    gen = torch.Generator(device=DEV).manual_seed(1)
    cap = 2 * 2 ** 30  # K and V; one layout's copy and its temporaries come on top, one layout at a time
    for kvh in ([2, 8] if DRY else [8, 32]):
        for B in batches:
            for L in seqs:
                kvb = 2 * B * kvh * L * D * 2
                mib = round(kvb / 2 ** 20, 1)
                if kvb > cap:
                    for lay in ('contiguous', 'paged16', 'paged64', 'sdpa_repeat'):
                        row(lay, kvh, B, L, 'skipped: K and V over 2 GiB', 'NA', mib, 'NA', 'NA')
                    continue
                q = torch.randn(B, H, D, generator=gen, device=DEV, dtype=torch.float32).to(DT)
                k = torch.randn(B, kvh, L, D, generator=gen, device=DEV, dtype=torch.float32).to(DT)
                v = torch.randn(B, kvh, L, D, generator=gen, device=DEV, dtype=torch.float32).to(DT)
                lens = torch.full((B,), L, dtype=torch.int32, device=DEV)
                ref = ref_attention(q, k, v, lens)

                def paged(page):
                    # the same K and V cut into pages stored in a shuffled order
                    nb = B * L // page
                    perm = torch.randperm(nb, generator=torch.Generator().manual_seed(page)).to(DEV)
                    kp = torch.empty(nb, kvh, page, D, device=DEV, dtype=DT)
                    kp[perm] = k.view(B, kvh, L // page, page, D).permute(0, 2, 1, 3, 4).reshape(nb, kvh, page, D)
                    vp = torch.empty_like(kp)
                    vp[perm] = v.view(B, kvh, L // page, page, D).permute(0, 2, 1, 3, 4).reshape(nb, kvh, page, D)
                    bt = perm.view(B, L // page).to(torch.int32)
                    return lambda: decode_attention(q, kp, vp, lens, L, paged=True, bt=bt, block_n=page)

                def sdpa():
                    g = H // kvh
                    return F.scaled_dot_product_attention(q.unsqueeze(2), k.repeat_interleave(g, 1),
                                                          v.repeat_interleave(g, 1)).squeeze(2)
                makers = [('contiguous', lambda: (lambda: decode_attention(q, k, v, lens, L))),
                          ('paged16', lambda: paged(16)), ('paged64', lambda: paged(64))]
                if B * H * L * D * 2 * 2 <= 2 * cap:
                    makers.append(('sdpa_repeat', lambda: sdpa))
                else:
                    row('sdpa_repeat', kvh, B, L, 'skipped: repeated K and V over 4 GiB', 'NA', mib, 'NA', 'NA')
                for lay, make in makers:
                    fn = None
                    try:
                        fn = make()
                        err = (fn().float() - ref).abs().max().item()
                        t = dryrun.bench_us(fn)
                        row(lay, kvh, B, L, check(err < 2e-2, f'decode_attention {lay} {kvh} {B} {L}: {err}'), t,
                            mib, kvb / t / 1e3, err)
                    except torch.OutOfMemoryError:
                        row(lay, kvh, B, L, 'OOM', 'NA', mib, 'NA', 'NA')
                    except Exception as ex:  # noqa: BLE001 - recorded, and a failure: these kernels must run
                        row(lay, kvh, B, L, check(False, f'decode_attention {lay} {kvh} {B} {L}: '
                                                         f'{str(ex).splitlines()[0][:100]}'), 'NA', mib, 'NA', 'NA')
                    del fn
                    dryrun.empty_cache()
                del q, k, v, ref
                dryrun.empty_cache()


def exp_decode(model):
    c = model.c
    # the check compares each layer's attention output for the new token (the residual stream would hide a
    # wrong cache), and the hidden state
    table('decode', ['seq', 'nocache_ms', 'cache_ms', 'speedup', 'prefill_ms', 'prefill_tok_per_s',
                     'decode_tok_per_s', 'attn_max_rel_diff', 'hidden_max_rel_diff', 'status'])
    seqs = [16, 32] if DRY else [128, 256, 512, 1024, 2048, 4096]
    gen = torch.Generator(device=DEV).manual_seed(2)
    tokens = torch.randint(0, c['vocab'], (1, max(seqs) + 1), generator=gen, device=DEV)
    for L in seqs:
        with torch.no_grad():
            # without a cache, the next token's hidden state needs the whole sequence again
            full = lambda: model.prefill(tokens[:, :L + 1])[0]  # noqa: E731
            tr_full, tr_step = [], []
            h_full = model.prefill(tokens[:, :L + 1], tr_full)[0][0, -1]
            t_nocache = dryrun.bench_us(full, warmup=2, reps=5)
            # with a cache: prefill L tokens once, then one step for token L
            pre = lambda: model.prefill(tokens[:, :L])  # noqa: E731
            t_prefill = dryrun.bench_us(lambda: pre()[0], warmup=2, reps=5)
            _, kv = pre()
            cache = Contiguous(c, 1, L + 1)
            cache.fill(kv)
            pos = torch.tensor([L], dtype=torch.int32, device=DEV)
            step = lambda: model.decode(tokens[:, L], cache, pos)  # noqa: E731
            h_step = model.decode(tokens[:, L], cache, pos, tr_step)[0]
            t_cache = dryrun.bench_us(step)
        ea = max(((a.float() - b.float()).abs().max() / a.float().abs().max()).item() for a, b in zip(tr_full, tr_step))
        eh = ((h_full.float() - h_step.float()).abs().max() / h_full.float().abs().max()).item()
        row(L, t_nocache / 1e3, t_cache / 1e3, t_nocache / t_cache, t_prefill / 1e3, L / (t_prefill / 1e6),
            1 / (t_cache / 1e6), ea, eh, check(ea < 2e-2 and eh < 2e-2, f'decode {L}: attention {ea}, hidden {eh}'))
        del cache, kv
        dryrun.empty_cache()


def exp_decode_batch(model):
    c = model.c
    table('decode_batch', ['batch', 'seq', 'step_ms', 'tok_per_s', 'weight_mib', 'kv_mib', 'gb_per_s'])
    L = 64 if DRY else 1024
    gen = torch.Generator(device=DEV).manual_seed(3)
    for B in ([1, 2] if DRY else [1, 2, 4, 8, 16, 32, 64]):
        cache = Contiguous(c, B, L + 1)
        for t in cache.k + cache.v:
            t[:, :, :L].copy_(torch.randn(t[:, :, :L].shape, generator=gen, device=DEV, dtype=torch.float32))
        tok = torch.randint(0, c['vocab'], (B,), generator=gen, device=DEV)
        pos = torch.full((B,), L, dtype=torch.int32, device=DEV)
        with torch.no_grad():
            t = dryrun.bench_us(lambda: model.decode(tok, cache, pos))
        wb, kb = model.weight_bytes(), B * (L + 1) * kv_bytes_per_token(c)
        row(B, L, t / 1e3, B / (t / 1e6), round(wb / 2 ** 20, 1), round(kb / 2 ** 20, 1), (wb + kb) / t / 1e3)
        del cache
        dryrun.empty_cache()


def exp_kv_memory(model):
    c = model.c
    table('kv_memory', ['layout', 'batch', 'tokens', 'model_mib', 'allocated_mib', 'reserved_mib', 'peak_mib',
                        'allocated_over_model'])
    per = kv_bytes_per_token(c)
    L = 64 if DRY else 2048
    for B in ([1, 2] if DRY else [1, 8]):
        # allocated at once for max_len tokens
        dryrun.empty_cache()
        a0 = dryrun.mem_allocated()
        dryrun.reset_peak()
        cache = Contiguous(c, B, L)
        dryrun.sync()
        row('preallocated', B, L, round(B * L * per / 2 ** 20, 2), round((dryrun.mem_allocated() - a0) / 2 ** 20, 2),
            round(dryrun.mem_reserved() / 2 ** 20, 2), round((dryrun.mem_peak() - a0) / 2 ** 20, 2),
            (dryrun.mem_allocated() - a0) / (B * L * per))
        del cache
        # grown by one token per step with torch.cat, as a simple generate loop does
        dryrun.empty_cache()
        a0 = dryrun.mem_allocated()
        r0 = dryrun.mem_reserved()
        dryrun.reset_peak()
        ks = [torch.zeros(B, c['kv_heads'], 0, c['head_dim'], device=DEV, dtype=DT) for _ in range(2 * c['layers'])]
        one = torch.zeros(B, c['kv_heads'], 1, c['head_dim'], device=DEV, dtype=DT)
        marks = {L // 4, L // 2, L}
        for t in range(1, L + 1):
            ks = [torch.cat([x, one], dim=2) for x in ks]
            if t in marks:
                dryrun.sync()
                row('concatenated', B, t, round(B * t * per / 2 ** 20, 2), round((dryrun.mem_allocated() - a0) / 2 ** 20, 2),
                    round((dryrun.mem_reserved() - r0) / 2 ** 20, 2), round((dryrun.mem_peak() - a0) / 2 ** 20, 2),
                    (dryrun.mem_allocated() - a0) / (B * t * per))
        del ks, one
        # paged: pages of 16 tokens taken from a pool as the sequences grow (the pool is counted as used)
        dryrun.empty_cache()
        a0 = dryrun.mem_allocated()
        page = 16
        pool = Paged(c, B * triton.cdiv(L, page), page)
        used = 0
        for t in sorted(marks):
            for s in range(B):
                pool.ensure(s, t)
            used = sum(len(v) for v in pool.tables.values())
            row('paged16', B, t, round(B * t * per / 2 ** 20, 2), round(used * page * per / 2 ** 20, 2),
                round((dryrun.mem_allocated() - a0) / 2 ** 20, 2), 'NA', used * page / (B * t))
        del pool
        dryrun.empty_cache()


def exp_fragmentation():
    """A model: share of reserved KV memory that holds tokens, for seeded request lengths."""
    table('fragmentation', ['scheme', 'requests', 'max_len', 'tokens', 'reserved_tokens', 'utilisation'])
    rnd = random.Random(7)
    max_len = 2048
    lens = [min(max_len, rnd.randint(16, 512) + rnd.randint(16, 1024)) for _ in range(1000)]
    tok = sum(lens)
    row('reserve_max_len', len(lens), max_len, tok, len(lens) * max_len, tok / (len(lens) * max_len))
    for page in (16, 32, 64):
        res = sum(-(-n // page) * page for n in lens)
        row(f'paged{page}', len(lens), max_len, tok, res, tok / res)


def exp_batching(model):
    c = model.c
    n_req, prompt, slots, page = (8, 16, 3, 16) if DRY else (64, 128, 16, 16)
    rnd = random.Random(11)
    outs = [rnd.randint(2, 12) if DRY else rnd.randint(16, 512) for _ in range(n_req)]
    gen = torch.Generator(device=DEV).manual_seed(5)
    prompts = torch.randint(0, c['vocab'], (n_req, prompt), generator=gen, device=DEV)
    steps_tok = torch.randint(0, c['vocab'], (n_req, max(outs)), generator=gen, device=DEV)
    table('batching', ['mode', 'requests', 'slots', 'prompt', 'prefills', 'decode_steps', 'slot_steps',
                       'useful_tokens', 'wall_s', 'useful_tok_per_s', 'max_rel_diff', 'status'])
    pages_per = triton.cdiv(prompt + max(outs), page)
    final = {}

    def run(mode):
        pool = Paged(c, slots * pages_per + 1, page)
        steps = slot_steps = prefills = 0
        last = {}
        waiting = list(range(n_req))
        active = []  # request ids
        done_at = {}
        dryrun.sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            while waiting or active:
                # admit: static only when the whole group has finished, continuous whenever a slot is free
                if (mode == 'static' and not active) or mode == 'continuous':
                    new = []
                    while waiting and len(active) + len(new) < slots:
                        new.append(waiting.pop(0))
                    if new:
                        for r in new:
                            pool.ensure(r, prompt + (max(outs[x] for x in new) if mode == 'static' else outs[r]))
                        _, kv = model.prefill(prompts[new])
                        prefills += 1
                        pool.fill(new, kv)
                        active += new
                        done_at.update({r: 0 for r in new})
                        if mode == 'static':
                            group_len = max(outs[r] for r in new)
                # one decode step for every active request
                pos = [prompt + done_at[r] for r in active]
                pool.bind(active, [p + 1 for p in pos])
                tok = torch.stack([steps_tok[r, min(done_at[r], outs[r] - 1)] for r in active])
                tr = []
                model.decode(tok, pool, torch.tensor(pos, dtype=torch.int32, device=DEV), tr)
                steps += 1
                slot_steps += len(active)
                for j, r in enumerate(active):
                    done_at[r] += 1
                    if done_at[r] == outs[r]:
                        # every layer's attention output for the request's last token
                        last[r] = torch.cat([t[j] for t in tr]).float()
                if mode == 'continuous':
                    fin = [r for r in active if done_at[r] >= outs[r]]
                else:
                    fin = list(active) if max(done_at[r] for r in active) >= group_len else []
                for r in fin:
                    pool.release(r)
                    active.remove(r)
        dryrun.sync()
        return prefills, steps, slot_steps, time.perf_counter() - t0, last

    for mode in ('static', 'continuous'):
        run(mode)  # warm-up: compiles the kernels for every split count
        prefills, steps, slot_steps, wall, last = run(mode)
        final[mode] = last
        useful = sum(outs)
        if mode == 'static':
            row(mode, n_req, slots, prompt, prefills, steps, slot_steps, useful, wall, useful / wall, 0, 'ok')
        else:
            diff = max(((final['static'][r] - last[r]).abs().max() / final['static'][r].abs().max()).item()
                       for r in range(n_req))
            row(mode, n_req, slots, prompt, prefills, steps, slot_steps, useful, wall, useful / wall, diff,
                check(diff < 2e-2, f'batching: continuous against static {diff}'))


def main():
    dryrun.meta()
    c = CFG
    print(f"# model\tdecoder, d_model {c['d']}, {c['heads']} query heads, {c['kv_heads']} key-value heads, head size "
          f"{c['head_dim']}, d_ff {c['ff']} (SiLU-gated), {c['layers']} layers, RMSNorm, fp16, random weights, no "
          f"rotary embedding, no vocabulary projection")
    print(f'# kv_bytes_per_token\t{kv_bytes_per_token(c)} (2 x layers x kv_heads x head_dim x 2 bytes)')
    print('# timing\tmedian of CUDA-event samples after warm-up (common.bench_us), unless a table says wall')
    common.seed(0) if not DRY else torch.manual_seed(0)
    exp_decode_attention()
    exp_fragmentation()
    model = Model(c)
    print(f'# weight_mib\t{model.weight_bytes() / 2 ** 20:.1f} (the layers; the embedding table is read one row per token)')
    exp_decode(model)
    exp_decode_batch(model)
    exp_kv_memory(model)
    exp_batching(model)
    if FAIL:
        print(f'{len(FAIL)} check(s) failed', file=sys.stderr)
        sys.exit(3)


if __name__ == '__main__':
    main()
