"""Compare mirror.py with a Hugging Face capture, layer by layer (CPU only, no ttnn).

usage: check_mirror.py CAPTURE.pt WEIGHTS.safetensors DTYPE(bf16|fp32) MOE_MODE(loop|dense) OUT.json

Records, per layer: free-running error (each layer fed the mirror's own previous output), teacher-forced error with the mirror's
own routing and with the captured routing (each layer fed the captured input, so errors do not accumulate), router expert-set
agreement, logits, and 8 teacher-forced decode steps. CAPTURE.pt is a trusted file made on this machine by hf_capture.py.
"""
import sys, json, time, pathlib, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mirror import *
cap, weights, dt, mode, out = sys.argv[1:6]
img = pathlib.Path(cap).stem
dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dt]
torch.set_num_threads(12)
R = torch.load(cap, weights_only=False)
W = load_weights(weights, dtype)
m = Mirror(W, dtype, mode)
def cmp(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return dict(cos=float(torch.nn.functional.cosine_similarity(a, b, dim=0)), maxabs=float((a - b).abs().max()),
                rel=float((a - b).norm() / b.norm()))
res = {"image": img, "dtype": dt, "moe": mode, "prefill": {}, "decode": {}}
t = time.time()
col = {}
with torch.inference_mode():
    h = m.forward(R["embeds"].to(dtype), 0, col)
    for i in range(NL):
        res["prefill"][i] = cmp(col[i], R["layers_prefill"][i])
    # routing: same expert sets? same weights?
    rt = {}
    for i in range(1, NL):
        ids, w = col[("route", i)]; rids, rw = R["routes_prefill"][i]
        sameset = (ids.sort(-1).values == rids.sort(-1).values).all(-1)
        rt[i] = dict(token_set_match=float(sameset.float().mean()))
    res["routing_prefill"] = rt
    lg = m.logits(h); ref = R["logits_prefill"]
    res["logits_prefill"] = dict(**cmp(lg, ref), top1=int(lg.argmax()), ref_top1=int(ref.argmax()))
    res["prefill_seconds"] = time.time() - t
    # decode: feed the REFERENCE token ids (teacher forcing) so every step is comparable
    ids = R["ids"]; ok = 0
    for s in range(8):
        e = W["model.embed_tokens.weight"][ids[s]].unsqueeze(0)
        col = {}
        h = m.forward(e, 1060 + s, col)
        d = {i: cmp(col[i], R["layers_decode"][s][i]) for i in range(NL)}
        lg = m.logits(h); ref = R["logits_decode"][s]
        rr = {}
        for i in range(1, NL):
            a, _ = col[("route", i)]; b, _ = R["routes_decode"][s][i]
            rr[i] = bool((a.sort(-1).values == b.sort(-1).values).all())
        res["decode"][s] = dict(layers=d, logits=cmp(lg, ref), top1=int(lg.argmax()), ref_next=ids[s + 1],
                                match=int(lg.argmax()) == ids[s + 1], route_set_match=rr)
        ok += res["decode"][s]["match"]
    res["decode_top1_matches"] = ok

    # ---- teacher-forced: each layer sees the REFERENCE input, so errors do not accumulate ----
    for rmode in ("own_routing", "ref_routing"):
        m2 = Mirror(W, dtype, mode)
        tfres = {"prefill": {}, "decode": {}}
        for i in range(NL):
            hin = R["embeds"].to(dtype) if i == 0 else R["layers_prefill"][i - 1].to(dtype)
            if i > 0 and rmode == "ref_routing":
                rids, rw = R["routes_prefill"][i]
                m2.route = lambda ii, x, rids=rids, rw=rw: (rids, rw)
            elif i > 0:
                m2.__dict__.pop("route", None)
            tfres["prefill"][i] = cmp(m2.layer(i, hin, 0), R["layers_prefill"][i])
        for s in range(8):
            for i in range(NL):
                hin = (W["model.embed_tokens.weight"][ids[s]].unsqueeze(0) if i == 0 else R["layers_decode"][s][i - 1].to(dtype))
                if i > 0 and rmode == "ref_routing":
                    rids, rw = R["routes_decode"][s][i]
                    m2.route = lambda ii, x, rids=rids, rw=rw: (rids, rw)
                elif i > 0:
                    m2.__dict__.pop("route", None)
                tfres["decode"][f"{s}.{i}"] = cmp(m2.layer(i, hin, 1060 + s), R["layers_decode"][s][i])
        res["tf_" + rmode] = tfres
json.dump(res, open(out, "w"), indent=1)
print(img, dt, mode, "prefill logits", res["logits_prefill"], "decode top1", ok, "/8")
print("worst prefill layer cos", min(v["cos"] for v in res["prefill"].values()), "last", res["prefill"][11])
