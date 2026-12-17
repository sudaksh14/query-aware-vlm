"""Elastic Qwen3 runtime for the Orin (plan Stage 4): the deployment path of the doubly elastic VLM.

One fp16 weight copy. Width w is a zero-copy prefix view of every weight, so switching width costs nothing:
  * layout "prefix" (the planned runtime): q/k/v fused per GQA group ([q heads of group j, k_j, v_j] rows), gate/up
    fused per FFN unit ([gate_u, up_u] rows), o_proj and down_proj stored transposed. Every width is then a
    contiguous row prefix of each matrix: one GEMV for qkv, one for gate/up, one each for o and down.
  * layout "hf": the Hugging Face tensors as they are; o_proj and down_proj widths are strided column slices.
A static KV cache [B, n_kv, L_max, hd] per layer is written at prefill width w_p and read by decode at w_d <= w_p
through a view of its first groups(w_d) heads (narrowing during decode is free; widening needs a re-prefill).
Decode is one CUDA graph per (context window, w_d): embed the last token, all layers, LM head, argmax, write the
token back and advance the position on the GPU, so n tokens are n graph replays with no host work in between.
Attention at decode reads the whole window [0, L_win) with a mask (constant cost per token, by design).

Width rounding follows delvlm.elastic.WidthSpec: groups = round(n_kv w), heads = groups * n_q / n_kv,
FFN units = round(d_ff w). Weights are random for timing (speed does not depend on values) or copied from a
Hugging Face Qwen3 model (`from_hf`, for the equivalence test).
"""
import math

import torch
import torch.nn.functional as F


class Spec:
    def __init__(self, cfg):
        self.H, self.n_layers, self.nq, self.nkv = cfg.hidden_size, cfg.num_hidden_layers, \
            cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or self.H // self.nq
        self.F, self.V, self.eps = cfg.intermediate_size, cfg.vocab_size, cfg.rms_norm_eps
        self.theta = getattr(cfg, "rope_theta", 1e6)
        self.qpk = self.nq // self.nkv

    def groups(self, w):
        return max(1, int(round(self.nkv * w)))

    def heads(self, w):
        return self.groups(w) * self.qpk

    def ffn(self, w):
        return max(1, int(round(self.F * w)))

    def layer_bytes(self, w, dsize=2):
        """Weight bytes one decode token reads in one layer at width w (norms included)."""
        g, h, f = self.groups(w), self.heads(w), self.ffn(w)
        return dsize * (self.H * (h + 2 * g) * self.hd + h * self.hd * self.H + 3 * f * self.H + 2 * self.H
                        + 2 * self.hd)

    def decode_bytes(self, w, ctx=0, batch=1, dsize=2):
        """Bytes per decode step: all layers at w, final norm, LM head (tied, full), KV of ctx positions."""
        kv = 2 * self.n_layers * self.groups(w) * self.hd * ctx * dsize * batch
        return self.n_layers * self.layer_bytes(w, dsize) + self.H * dsize + self.V * self.H * dsize + kv

    def kv_bytes(self, ctx, w=1.0, batch=1, dsize=2):
        return 2 * self.n_layers * self.groups(w) * self.hd * ctx * dsize * batch


def _rms(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def _rope(x, cos, sin):  # x [B, T, h, hd]; cos/sin [T, hd]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * c + torch.cat((-x2, x1), dim=-1) * s


class ElasticQwen3:
    def __init__(self, cfg, max_len, batch=1, dtype=torch.float16, layout="prefix", device="cuda", emb=None,
                 init=True, seed=0):
        self.s, self.cfg, self.dtype, self.layout, self.dev = Spec(cfg), cfg, dtype, layout, device
        self.B, self.max_len = batch, max_len
        s = self.s
        g = torch.Generator(device=device).manual_seed(seed)

        def rnd(*shape):
            t = torch.empty(*shape, device=device, dtype=dtype)
            if init:
                t.normal_(0, 0.02, generator=g)
            return t
        self.emb = emb if emb is not None else rnd(s.V, s.H)   # tied: also the LM head
        self.norm = torch.ones(s.H, device=device, dtype=dtype)
        self.layers = []
        for _ in range(s.n_layers):
            p = dict(ln1=torch.ones(s.H, device=device, dtype=dtype), ln2=torch.ones(s.H, device=device, dtype=dtype),
                     qn=torch.ones(s.hd, device=device, dtype=dtype), kn=torch.ones(s.hd, device=device, dtype=dtype))
            if layout == "prefix":
                p["Wqkv"] = rnd(s.nkv * (s.qpk + 2) * s.hd, s.H)
                p["WoT"] = rnd(s.nq * s.hd, s.H)
                p["Wgu"] = rnd(2 * s.F, s.H)
                p["WdT"] = rnd(s.F, s.H)
            else:
                p["Wq"], p["Wk"], p["Wv"] = rnd(s.nq * s.hd, s.H), rnd(s.nkv * s.hd, s.H), rnd(s.nkv * s.hd, s.H)
                p["Wo"] = rnd(s.H, s.nq * s.hd)
                p["Wg"], p["Wu"], p["Wd"] = rnd(s.F, s.H), rnd(s.F, s.H), rnd(s.H, s.F)
            self.layers.append(p)
        # static KV cache, rope tables, GPU-side decode state
        self.K = torch.zeros(s.n_layers, batch, s.nkv, max_len, s.hd, device=device, dtype=dtype)
        self.Vc = torch.zeros_like(self.K)
        inv = 1.0 / (s.theta ** (torch.arange(0, s.hd, 2, device=device, dtype=torch.float32) / s.hd))
        fr = torch.outer(torch.arange(max_len, device=device, dtype=torch.float32), inv)
        e = torch.cat((fr, fr), dim=-1)
        self.cos, self.sin = e.cos().to(dtype), e.sin().to(dtype)
        self.ar = torch.arange(max_len, device=device)
        self.tok = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.cur = torch.zeros(1, dtype=torch.long, device=device)
        self.pool = torch.cuda.graph_pool_handle()

    # ------------------------------------------------------------------ weights from Hugging Face (tests)
    @torch.no_grad()
    def load_hf(self, hf):
        s, m = self.s, hf.model
        self.emb.copy_(m.embed_tokens.weight)
        self.norm.copy_(m.norm.weight)
        for p, L in zip(self.layers, m.layers):
            a, f = L.self_attn, L.mlp
            p["ln1"].copy_(L.input_layernorm.weight); p["ln2"].copy_(L.post_attention_layernorm.weight)
            p["qn"].copy_(a.q_norm.weight); p["kn"].copy_(a.k_norm.weight)
            if self.layout == "prefix":
                q = a.q_proj.weight.view(s.nkv, s.qpk, s.hd, s.H)
                k = a.k_proj.weight.view(s.nkv, 1, s.hd, s.H)
                v = a.v_proj.weight.view(s.nkv, 1, s.hd, s.H)
                p["Wqkv"].copy_(torch.cat((q, k, v), 1).reshape(-1, s.H))
                p["WoT"].copy_(a.o_proj.weight.t())
                p["Wgu"].copy_(torch.stack((f.gate_proj.weight, f.up_proj.weight), 1).reshape(-1, s.H))
                p["WdT"].copy_(f.down_proj.weight.t())
            else:
                for k_, t in (("Wq", a.q_proj), ("Wk", a.k_proj), ("Wv", a.v_proj), ("Wo", a.o_proj),
                              ("Wg", f.gate_proj), ("Wu", f.up_proj), ("Wd", f.down_proj)):
                    p[k_].copy_(t.weight)
        return self

    def weight_bytes(self):
        n = self.emb.numel() + self.norm.numel() + sum(t.numel() for p in self.layers for t in p.values())
        return n * self.emb.element_size()

    # ------------------------------------------------------------------ forward pieces
    def _layer(self, i, x, pos, w, win):
        """x [B, T, H]; pos [T] (device); decode if win is not None (T == 1, attend over the window [0, win))."""
        s, p = self.s, self.layers[i]
        g, h, f = s.groups(w), s.heads(w), s.ffn(w)
        B, T, _ = x.shape
        y = _rms(x, p["ln1"], s.eps)
        if self.layout == "prefix":
            qkv = F.linear(y, p["Wqkv"][: g * (s.qpk + 2) * s.hd]).view(B, T, g, s.qpk + 2, s.hd)
            q = qkv[:, :, :, : s.qpk].reshape(B, T, h, s.hd)
            k, v = qkv[:, :, :, s.qpk], qkv[:, :, :, s.qpk + 1]
        else:
            q = F.linear(y, p["Wq"][: h * s.hd]).view(B, T, h, s.hd)
            k = F.linear(y, p["Wk"][: g * s.hd]).view(B, T, g, s.hd)
            v = F.linear(y, p["Wv"][: g * s.hd]).view(B, T, g, s.hd)
        q, k = _rms(q, p["qn"], s.eps), _rms(k, p["kn"], s.eps)
        cos, sin = self.cos.index_select(0, pos), self.sin.index_select(0, pos)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        Kc, Vc = self.K[i][:, :g], self.Vc[i][:, :g]          # views: the first g KV groups
        Kc.index_copy_(2, pos, k.transpose(1, 2))
        Vc.index_copy_(2, pos, v.transpose(1, 2))
        if win is None:   # prefill from position 0: causal attention over the new tokens
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               is_causal=True, enable_gqa=True)        # [B, h, T, hd]
            o = o.transpose(1, 2).reshape(B, T, h * s.hd)
        else:             # one token: grouped attention over the cached window, no KV repeat
            qg = q.view(B, g, s.qpk, s.hd)
            sc = torch.matmul(qg, Kc[:, :, :win].transpose(-1, -2)).float() * (s.hd ** -0.5) + self._mask
            pr = torch.softmax(sc, -1).to(x.dtype)
            o = torch.matmul(pr, Vc[:, :, :win]).reshape(B, 1, h * s.hd)
        if self.layout == "prefix":
            x = x + torch.matmul(o, p["WoT"][: h * s.hd])
        else:
            x = x + F.linear(o, p["Wo"][:, : h * s.hd])
        y = _rms(x, p["ln2"], s.eps)
        if self.layout == "prefix":
            gu = F.linear(y, p["Wgu"][: 2 * f]).view(B, T, f, 2)
            x = x + torch.matmul(F.silu(gu[..., 0]) * gu[..., 1], p["WdT"][:f])
        else:
            a = F.silu(F.linear(y, p["Wg"][:f])) * F.linear(y, p["Wu"][:f])
            x = x + F.linear(a, p["Wd"][:, :f])
        return x

    def _head(self, x):
        return F.linear(_rms(x, self.norm, self.s.eps), self.emb)

    def prefill_logits(self, embeds, w=1.0):
        """Prompt (visual + text embeddings) from position 0 at width w; returns last-position logits [B, V]."""
        T = embeds.shape[1]
        pos = self.ar[:T]
        x = embeds
        for i in range(self.s.n_layers):
            x = self._layer(i, x, pos, w, None)
        self.cur.fill_(T)
        return self._head(x[:, -1:])[:, 0]

    def decode_logits(self, tok, w, win):
        """One token per sequence at position self.cur, width w, attention over [0, win). Advances cur."""
        pos = self.cur
        self._mask = torch.where(self.ar[:win] <= pos, 0.0, float("-inf"))
        x = F.embedding(tok, self.emb)
        for i in range(self.s.n_layers):
            x = self._layer(i, x, pos, w, win)
        self.cur.add_(1)
        return self._head(x)[:, 0]

    # ------------------------------------------------------------------ graphs
    def _capture(self, fn, private=False):
        """private: the graph gets its own memory pool. Needed for graphs that are deleted later: deleting a graph of
        a shared pool and capturing into that pool again trips the caching allocator's use_count assert (torch 2.8)."""
        cur, tok = self.cur.clone(), self.tok.clone()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        self.cur.copy_(cur); self.tok.copy_(tok)
        with torch.cuda.graph(g, pool=None if private else self.pool):
            fn()
        self.cur.copy_(cur); self.tok.copy_(tok)
        return g

    def graph_prefill(self, inp, w=1.0, private=False):
        """inp: static [B, T, H] buffer the caller fills; replay writes the first token into self.tok."""
        def fn():
            self.tok.copy_(self.prefill_logits(inp, w).argmax(-1, keepdim=True))
        return self._capture(fn, private)

    def graph_decode(self, w, win, private=False):
        def fn():
            self.tok.copy_(self.decode_logits(self.tok, w, win).argmax(-1, keepdim=True))
        return self._capture(fn, private)
