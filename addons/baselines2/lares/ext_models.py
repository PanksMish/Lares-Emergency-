"""Re-implementations of the external baselines of the accepted LARES manuscript, for the same data and pipeline.

  STACL      wait-k, Transformer-base size (6+6, d 512, ffn 2048, 8 heads)            -> preset "stacl"
  MobileNMT  10 MB configuration: 12+2 layers, d 256, ffn 512, 4 heads; INT8 at test     -> preset "mobilenmt"
  EdgeFormer 12+2 layers, d 512; 2 shared encoder FFN groups (2048), 4 shared attention groups,
             interleaved decoder with shared lightweight FFNs (d/4), Adapter-LA rank 32 on Q,V -> preset "edgeformer"
  DiG-SST    (text variant) bidirectional 3+3 model trained on full + prefix-to-full pairs, a divergence
             predictor over frozen decoder states, hybrid divergence / wait-k read-write policy

These are re-implementations from the papers' descriptions, trained with the same recipe as all other systems
(no sequence-level knowledge distillation), not the authors' released models.
"""
import math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import lares.model as M
import lares.data as Dt
from lares.data import PAD, BOS, EOS, IGNORE, pad

EXTRA_PRESETS = {
    "stacl": dict(d=512, ff=2048, heads=8, enc_layers=6, dec_layers=6, dropout=0.3),
    "mobilenmt": dict(d=256, ff=512, heads=4, enc_layers=12, dec_layers=2, dropout=0.1),
    "edgeformer": dict(arch="edgeformer", d=512, heads=8, dropout=0.1),
}


class LoRA(nn.Module):
    def __init__(s, d, r):
        super().__init__()
        s.a, s.b = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)
        nn.init.zeros_(s.b.weight)

    def forward(s, x):
        return s.b(s.a(x))


def ffn(d, h, p):
    return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, d))


class EdgeFormer(nn.Module):
    """Same interface as lares.model.LARES (encode / decode / decode_inc / logits / forward)."""

    def __init__(s, vocab, d=512, heads=8, dropout=0.1, enc_layers=12, dec_layers=2, enc_ffn=2048, dec_ffn=None,
                 lora_rank=32, causal_encoder=False, waitk=None, arch="edgeformer", **_):
        super().__init__()
        dec_ffn = dec_ffn or d // 4
        s.cfg = dict(arch="edgeformer", vocab=vocab, d=d, heads=heads, dropout=dropout, enc_layers=enc_layers,
                     dec_layers=dec_layers, enc_ffn=enc_ffn, dec_ffn=dec_ffn, lora_rank=lora_rank,
                     causal_encoder=causal_encoder, waitk=waitk)
        s.d, s.h, s.causal_encoder, s.waitk = d, heads, causal_encoder, waitk
        s.n_enc, s.n_dec = enc_layers, dec_layers
        s.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        nn.init.normal_(s.emb.weight, 0, d ** -0.5)
        s.attn = nn.ModuleList(M.Attn(d, heads, dropout) for _ in range(2 * dec_layers))        # 4 groups
        s.eff = nn.ModuleList(ffn(d, enc_ffn, dropout) for _ in range(2))                        # 2 groups
        s.dff = nn.ModuleList(ffn(d, dec_ffn, dropout) for _ in range(2))                        # shared by decoder layers
        s.eln = nn.ModuleList(nn.ModuleList([nn.LayerNorm(d), nn.LayerNorm(d)]) for _ in range(enc_layers))
        s.lq = nn.ModuleList(LoRA(d, lora_rank) for _ in range(enc_layers))
        s.lv = nn.ModuleList(LoRA(d, lora_rank) for _ in range(enc_layers))
        s.dec = nn.ModuleList(nn.ModuleList([nn.LayerNorm(d) for _ in range(4)]) for _ in range(dec_layers))
        s.en, s.dn, s.dp = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)

    def _ag(s, i):                                    # encoder layer -> attention group
        return min(i * len(s.attn) // s.n_enc, len(s.attn) - 1)

    def embed(s, x):
        return s.dp(s.emb(x) * math.sqrt(s.d) + M.sinus(x.shape[1], s.d, x.device))

    def _heads(s, t):
        B, L, D = t.shape
        return t.view(B, L, s.h, D // s.h).transpose(1, 2)

    def encode(s, src):
        B, S = src.shape
        m = (src != PAD)[:, None, None, :]
        if s.causal_encoder:
            m = m & torch.ones(S, S, dtype=torch.bool, device=src.device).tril()[None, None]
        x = s.embed(src)
        for i in range(s.n_enc):
            a, n1, n2 = s.attn[s._ag(i)], s.eln[i][0], s.eln[i][1]
            h = n1(x)
            q = s._heads(a.q(h) + s.lq[i](h)); k = s._heads(a.k(h)); v = s._heads(a.v(h) + s.lv[i](h))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=a.p if s.training else 0.0)
            x = x + s.dp(a.o(y.transpose(1, 2).reshape(B, S, s.d)))
            x = x + s.dp(s.eff[i * 2 // s.n_enc](n2(x)))
        return s.en(x)

    def _cross_mask(s, src, t0, L):
        S, dev = src.shape[1], src.device
        cross = (src != PAD)[:, None, None, :]
        if s.waitk:
            wk = torch.arange(S, device=dev)[None, :] < (torch.arange(t0, t0 + L, device=dev)[:, None] + s.waitk)
            cross = cross & wk[None, None]
        return cross

    def _dec_layer(s, l, x, self_m, cross, kv_self, kv_cross):
        ln = s.dec[l]
        sa, ca = s.attn[2 * l], s.attn[2 * l + 1]
        x = x + s.dp(sa(ln[0](x), None, self_m, kv=kv_self))
        x = x + s.dp(s.dff[0](ln[1](x)))
        x = x + s.dp(ca(ln[2](x), None, cross, kv=kv_cross))
        return x + s.dp(s.dff[1](ln[3](x)))

    def decode(s, tgt_in, mem, src, waitk=None):
        T = tgt_in.shape[1]
        self_m = torch.ones(T, T, dtype=torch.bool, device=src.device).tril()[None, None]
        cross = s._cross_mask(src, 0, T)
        x = s.embed(tgt_in)
        for l in range(s.n_dec):
            x = s._dec_layer(l, x, self_m, cross, s.attn[2 * l].kv(s.dec[l][0](x)), s.attn[2 * l + 1].kv(mem))
        return s.dn(x)

    def decode_inc(s, new_tokens, mem, src, cache, waitk=None):
        t0, L = cache.get("t", 0), new_tokens.shape[1]
        dev = src.device
        x = s.dp(s.emb(new_tokens) * math.sqrt(s.d) + M.sinus(t0 + L, s.d, dev)[t0:])
        self_m = torch.ones(L, t0 + L, dtype=torch.bool, device=dev).tril(diagonal=t0)[None, None]
        cross = s._cross_mask(src, t0, L)
        if "ck" not in cache:
            cache["ck"] = [s.attn[2 * l + 1].kv(mem) for l in range(s.n_dec)]
        for l in range(s.n_dec):
            kn, vn = s.attn[2 * l].kv(s.dec[l][0](x))
            if t0:
                kn, vn = torch.cat([cache["k"][l][0], kn], 2), torch.cat([cache["k"][l][1], vn], 2)
            cache["k"][l] = (kn, vn)
            x = s._dec_layer(l, x, self_m, cross, (kn, vn), cache["ck"][l])
        cache["t"] = t0 + L
        return s.dn(x)

    def logits(s, h):
        return F.linear(h, s.emb.weight)

    def forward(s, src, tgt_in):
        mem = s.encode(src)
        h = s.decode(tgt_in, mem, src)
        return s.logits(h), h, mem


_ORIG = M.LARES


def factory(*args, **kw):
    if kw.get("arch") == "edgeformer":
        return EdgeFormer(*args, **kw)
    kw.pop("arch", None)
    return _ORIG(*args, **kw)


def collate_prefix_full(corpus, ids, alpha=1.0, src_eos=True, rng=random):
    """DiG-SST style data: with prob. (1-alpha) a pair becomes (source prefix, FULL target)."""
    S, TI, TO, L = [], [], [], []
    for i in ids:
        x, y = corpus.src[i], corpus.tgt[i]
        n = len(x)
        if alpha < 1.0 and n > 1 and rng.random() > alpha:
            S.append(x[:rng.randint(1, n - 1)]); L.append(IGNORE)
        else:
            S.append(np.append(x, EOS) if src_eos else x); L.append(int(corpus.labels[i]))
        TI.append(np.concatenate([[BOS], y])); TO.append(np.append(y, EOS))
    return pad(S), pad(TI), pad(TO), torch.tensor(L)


def install(prefix_full=False):
    """Make train.py / evaluate.py see the extra presets and architectures (no file is modified)."""
    M.PRESETS.update(EXTRA_PRESETS)
    M.LARES = factory
    if prefix_full:
        Dt.collate = collate_prefix_full


# ------------------------------------------------------------------------------------------ DiG-SST policy
class DivergencePolicy(nn.Module):
    """3 causal self-attention layers over the frozen decoder's final states + one FC layer -> divergence in [0,1]."""

    def __init__(s, d=512, heads=8, layers=3, ff=1024, dropout=0.1):
        super().__init__()
        s.cfg = dict(d=d, heads=heads, layers=layers, ff=ff, dropout=dropout)
        s.layers = nn.ModuleList(M.Layer(d, ff, heads, dropout, False) for _ in range(layers))
        s.norm, s.out = nn.LayerNorm(d), nn.Linear(d, 1)

    def forward(s, h):
        T = h.shape[1]
        m = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()[None, None]
        for l in s.layers:
            h = l(h, m)
        return torch.sigmoid(s.out(s.norm(h))).squeeze(-1)


@torch.no_grad()
def dig_decode(model, policy, srcs, k=5, lam=0.1, bs=128, max_a=1.3, max_b=10):
    """Hybrid policy: WRITE when the predicted divergence is below lam or the wait-k bound g >= k + |Y| is reached,
    otherwise READ one source token. Greedy decoding; the encoder is re-run on the current prefix at every step.
    Returns tokens, g (source tokens read when each target token was written), events [(seen, n_new, seconds)]."""
    dev = next(model.parameters()).device
    N = len(srcs)
    out = [[] for _ in range(N)]; g = [[] for _ in range(N)]; events = [[] for _ in range(N)]
    order = sorted(range(N), key=lambda i: len(srcs[i]))
    for b in range(0, N, bs):
        ids = order[b:b + bs]
        read = {i: min(1, len(srcs[i])) for i in ids}
        pend = {i: 0.0 for i in ids}
        active = list(ids)
        while active:
            t0 = time.perf_counter()
            src = pad([list(srcs[i][:read[i]]) + ([EOS] if read[i] >= len(srcs[i]) else []) for i in active]).to(dev)
            ti = pad([[BOS] + out[i] for i in active]).to(dev)
            mem = model.encode(src)
            h = model.decode(ti, mem, src)
            last = (ti != PAD).sum(1) - 1
            ar = torch.arange(len(active), device=dev)
            tok = model.logits(h[ar, last]).argmax(-1).tolist()
            div = policy(h)[ar, last].tolist()
            dt = (time.perf_counter() - t0) / len(active)
            nxt = []
            for j, i in enumerate(active):
                n, t = len(srcs[i]), len(out[i])
                full = read[i] >= n
                write = full or div[j] < lam or read[i] >= min(k + t, n)
                if write and tok[j] == EOS and not full:
                    write = False                                    # never stop before the source is complete
                pend[i] += dt
                if write:
                    if tok[j] == EOS or t >= int(n * max_a + max_b):
                        events[i].append((read[i], 0, pend[i])); continue
                    out[i].append(tok[j]); g[i].append(read[i])
                    events[i].append((read[i], 1, pend[i])); pend[i] = 0.0
                else:
                    read[i] += 1
                nxt.append(i)
            active = nxt
    return out, g, events
