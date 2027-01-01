//! Vela 3.1 (`vllm-sr/vela3.1-pico-150m` and `vela3.1-pico-380m`): UltraBERT bidirectional
//! RoPE + RMSNorm + SwiGLU encoder with cosine/tau + MLP decision readout at `[O]` markers.
//!
//! Renders each question identically to `vela3_encoder.py` + `render31.py`:
//! `[BOS] [Q] instructions [O] key_1: desc_1 [O] key_2 ... [SEP_SCHEMA] [SEG_user] state [EOS]`

pub mod convert;

use crate::content::{Modality, Request};
use crate::json::Value;
use crate::kernels::{self, Rope};
use crate::math::{argmax, softmax};
use crate::store::{load_store, AlignedBuf, Store};
use crate::tokenizer::Tokenizer;
use std::any::Any;

const MK_Q: &str = "[Q]";
const MK_O: &str = "[O]";
const MK_SEP_SCHEMA: &str = "[SEP_SCHEMA]";
const MK_SEG_USER: &str = "[SEG_user]";

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub windows: Vec<Option<usize>>,
    pub rope_thetas: Vec<f32>,
    pub proj_dim: usize,
    pub tau: f32,
    pub bos_id: u32,
    pub eos_id: u32,
    pub mk_q: u32,
    pub mk_o: u32,
    pub mk_sep_schema: u32,
    pub mk_seg_user: u32,
    pub max_len: usize,
    pub vocab: usize,
}

impl Config {
    pub fn from_json(cfg: &Value) -> Result<Config, String> {
        let u = |k: &str| cfg.get(k).and_then(Value::as_usize).ok_or_else(|| format!("vela3 config: missing {k}"));
        let layers = u("num_hidden_layers")?;
        let windows_val = cfg
            .get("attention_windows")
            .and_then(Value::as_array)
            .ok_or("vela3 config: missing attention_windows")?;
        let windows: Vec<Option<usize>> = windows_val
            .iter()
            .map(|v| if matches!(v, Value::Null) { None } else { v.as_usize() })
            .collect();
        if windows.len() != layers {
            return Err(format!("vela3 config: attention_windows len {} != layers {layers}", windows.len()));
        }
        let thetas_val = cfg
            .get("rope_theta")
            .and_then(Value::as_array)
            .ok_or("vela3 config: missing rope_theta array")?;
        let rope_thetas: Vec<f32> = thetas_val
            .iter()
            .map(|v| v.as_f64().map(|x| x as f32).ok_or("vela3 config: bad rope_theta"))
            .collect::<Result<_, _>>()?;
        if rope_thetas.len() != layers {
            return Err(format!("vela3 config: rope_theta len {} != layers {layers}", rope_thetas.len()));
        }
        let mk = cfg.get("marker_ids").ok_or("vela3 config: missing marker_ids")?;
        let m = |k: &str| {
            mk.get(k)
                .and_then(Value::as_usize)
                .map(|x| x as u32)
                .ok_or_else(|| format!("vela3 config: missing marker_ids[{k}]"))
        };
        let tau = cfg.get("tau").and_then(Value::as_f64).ok_or("vela3 config: missing tau")? as f32;
        Ok(Config {
            hidden: u("hidden_size")?,
            inter: u("intermediate_size")?,
            layers,
            heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            rms_norm_eps: cfg.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            windows,
            rope_thetas,
            proj_dim: u("proj_dim")?,
            tau,
            bos_id: cfg.get("bos_token_id").and_then(Value::as_usize).unwrap_or(0) as u32,
            eos_id: cfg.get("eos_token_id").and_then(Value::as_usize).unwrap_or(0) as u32,
            mk_q: m(MK_Q)?,
            mk_o: m(MK_O)?,
            mk_sep_schema: m(MK_SEP_SCHEMA)?,
            mk_seg_user: m(MK_SEG_USER)?,
            max_len: cfg.get("max_len").and_then(Value::as_usize).unwrap_or(32768),
            vocab: u("vocab_size")?,
        })
    }
}

fn render_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Str(s) => s.clone(),
        other => other.to_json(),
    }
}

fn option_text(name: &str, desc: &str) -> String {
    if desc.is_empty() {
        name.to_string()
    } else {
        format!("{name}: {desc}")
    }
}

fn rms_norm_rows(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    let inv_d = 1.0 / d as f32;
    for r in 0..t {
        let xr = &x[r * d..(r + 1) * d];
        let or = &mut out[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let scale = 1.0 / (ss * inv_d + eps).sqrt();
        for i in 0..d {
            or[i] = xr[i] * scale * w[i];
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    heads: usize,
    hd: usize,
    window: Option<usize>,
    ctx: &mut [f32],
    scores: &mut Vec<f32>,
) {
    let w = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    scores.resize(len, 0.0);
    for h in 0..heads {
        let off = h * hd;
        for i in 0..len {
            let qi = &q[i * w + off..i * w + off + hd];
            let (lo, hi) = match window {
                Some(win) => (i.saturating_sub(win), (i + win + 1).min(len)),
                None => (0, len),
            };
            let mut m = f32::NEG_INFINITY;
            for j in lo..hi {
                let kj = &k[j * w + off..j * w + off + hd];
                let mut dot = 0.0f32;
                for c in 0..hd {
                    dot += qi[c] * kj[c];
                }
                let sc = dot * scale;
                scores[j] = sc;
                if sc > m {
                    m = sc;
                }
            }
            let mut sum = 0.0f32;
            for j in lo..hi {
                let e = (scores[j] - m).exp();
                scores[j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            let o = &mut ctx[i * w + off..i * w + off + hd];
            o.fill(0.0);
            for j in lo..hi {
                let p = scores[j] * inv;
                let vj = &v[j * w + off..j * w + off + hd];
                for c in 0..hd {
                    o[c] += p * vj[c];
                }
            }
        }
    }
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

struct Encoded {
    ids: Vec<u32>,
    q_pos: usize,
    opt_pos: Vec<usize>,
    names: Vec<String>,
    pool_start: usize,
    pool_end: usize,
}

pub struct Vela3Engine {
    pub cfg: Config,
    pub info: Value,
    pub modalities: Vec<Modality>,
    pub tok: Tokenizer,
    store: Store,
    ropes: Vec<Rope>,
    panel: Vec<f32>,
}

impl Vela3Engine {
    pub fn load(buf: AlignedBuf) -> Result<Vela3Engine, String> {
        let (store, header) = load_store(buf)?;
        let cfg = Config::from_json(header.config())?;
        let tok_bytes = &store.bytes()[header.tokenizer_offset..header.tokenizer_offset + header.tokenizer_size];
        let tok = Tokenizer::from_bytes(tok_bytes)?;
        let info = header.json.get("model").cloned().unwrap_or(Value::Null);

        let init_pos = 2048.min(cfg.max_len);
        let ropes: Vec<Rope> = cfg
            .rope_thetas
            .iter()
            .map(|&th| Rope::new(th, cfg.head_dim, init_pos))
            .collect();

        Ok(Vela3Engine {
            cfg,
            info,
            modalities: vec![Modality::Text],
            tok,
            store,
            ropes,
            panel: Vec::new(),
        })
    }

    fn ensure_ropes(&mut self, len: usize) {
        if let Some(first) = self.ropes.first() {
            let have = first.cos.len() / first.half;
            if len <= have {
                return;
            }
        }
        let target = len.next_power_of_two().min(self.cfg.max_len).max(len);
        self.ropes = self
            .cfg
            .rope_thetas
            .iter()
            .map(|&th| Rope::new(th, self.cfg.head_dim, target))
            .collect();
    }

    fn encode_question(&self, state_ids: &[u32], q: &Value) -> Result<(Encoded, bool), String> {
        let qtype = q.get("type").and_then(Value::as_str).unwrap_or("choice");
        let is_noul = qtype == "noul";
        if !is_noul && qtype != "choice" {
            return Err(format!("vela3: unsupported question type {qtype:?}"));
        }
        let instr = render_text(q.get("instructions").unwrap_or(&Value::Null));
        let mut opts: Vec<(String, String)> = Vec::new();
        if is_noul {
            let crit = q.get("criteria");
            let no_desc = crit.and_then(|c| c.get("false")).map(render_text).unwrap_or_default();
            let yes_desc = crit.and_then(|c| c.get("true")).map(render_text).unwrap_or_default();
            opts.push(("no".into(), no_desc));
            opts.push(("yes".into(), yes_desc));
        } else {
            let crit = q.get("criteria").ok_or("vela3: choice question missing criteria")?;
            match crit {
                Value::Object(entries) => {
                    for (k, v) in entries {
                        opts.push((k.clone(), render_text(v)));
                    }
                }
                Value::Array(items) => {
                    for v in items {
                        opts.push((render_text(v), String::new()));
                    }
                }
                _ => return Err("vela3: choice criteria must be object or array".into()),
            }
        }

        let mut ids = Vec::with_capacity(state_ids.len() + 64);
        ids.push(self.cfg.bos_id);
        let q_pos = ids.len();
        ids.push(self.cfg.mk_q);
        if !instr.is_empty() {
            ids.extend(self.tok.encode(&instr));
        }
        let mut opt_pos = Vec::with_capacity(opts.len());
        let mut names = Vec::with_capacity(opts.len());
        for (name, desc) in opts {
            opt_pos.push(ids.len());
            names.push(name.clone());
            ids.push(self.cfg.mk_o);
            let txt = option_text(&name, &desc);
            if !txt.is_empty() {
                ids.extend(self.tok.encode(&txt));
            }
        }
        ids.push(self.cfg.mk_sep_schema);
        let pool_start = ids.len();
        ids.push(self.cfg.mk_seg_user);
        ids.extend_from_slice(state_ids);
        let pool_end = ids.len();
        ids.push(self.cfg.eos_id);

        if ids.len() > self.cfg.max_len {
            return Err(format!("vela3: input length {} exceeds max_len {}", ids.len(), self.cfg.max_len));
        }
        Ok((Encoded { ids, q_pos, opt_pos, names, pool_start, pool_end }, is_noul))
    }

    fn forward_and_logits(&mut self, enc: &Encoded) -> Result<Vec<f32>, String> {
        let t = enc.ids.len();
        let d = self.cfg.hidden;
        let inter = self.cfg.inter;
        let heads = self.cfg.heads;
        let hd = self.cfg.head_dim;
        let w = heads * hd;

        self.ensure_ropes(t);

        let emb = self.store.info("enc.embed")?;
        let mut x = vec![0.0f32; t * d];
        for (r, &id) in enc.ids.iter().enumerate() {
            self.store.row(emb, id as usize, &mut x[r * d..(r + 1) * d]);
        }

        let mut norm_buf = vec![0.0f32; t * d];
        let mut q_buf = vec![0.0f32; t * w];
        let mut k_buf = vec![0.0f32; t * w];
        let mut v_buf = vec![0.0f32; t * w];
        let mut ctx = vec![0.0f32; t * w];
        let mut proj = vec![0.0f32; t * d];
        let mut gate = vec![0.0f32; t * inter];
        let mut up = vec![0.0f32; t * inter];
        let mut scores = Vec::new();

        for l in 0..self.cfg.layers {
            let ln1 = self.store.f32s(self.store.info(&format!("L.{l}.ln1"))?);
            rms_norm_rows(&x, t, d, ln1, self.cfg.rms_norm_eps, &mut norm_buf);

            let mq = self.store.mat(self.store.info(&format!("L.{l}.q"))?);
            let mk = self.store.mat(self.store.info(&format!("L.{l}.k"))?);
            let mv = self.store.mat(self.store.info(&format!("L.{l}.v"))?);
            let mo = self.store.mat(self.store.info(&format!("L.{l}.o"))?);
            kernels::linear(&norm_buf, t, mq, None, &mut q_buf, &mut self.panel);
            kernels::linear(&norm_buf, t, mk, None, &mut k_buf, &mut self.panel);
            kernels::linear(&norm_buf, t, mv, None, &mut v_buf, &mut self.panel);

            let rope = &self.ropes[l];
            for r in 0..t {
                for h in 0..heads {
                    rope.apply(&mut q_buf[r * w + h * hd..r * w + (h + 1) * hd], r);
                    rope.apply(&mut k_buf[r * w + h * hd..r * w + (h + 1) * hd], r);
                }
            }

            bidirectional_attention(
                &q_buf,
                &k_buf,
                &v_buf,
                t,
                heads,
                hd,
                self.cfg.windows[l],
                &mut ctx,
                &mut scores,
            );
            kernels::linear(&ctx, t, mo, None, &mut proj, &mut self.panel);
            for i in 0..t * d {
                x[i] += proj[i];
            }

            let ln2 = self.store.f32s(self.store.info(&format!("L.{l}.ln2"))?);
            rms_norm_rows(&x, t, d, ln2, self.cfg.rms_norm_eps, &mut norm_buf);
            let mg = self.store.mat(self.store.info(&format!("L.{l}.gate"))?);
            let mu = self.store.mat(self.store.info(&format!("L.{l}.up"))?);
            let md = self.store.mat(self.store.info(&format!("L.{l}.down"))?);
            kernels::linear(&norm_buf, t, mg, None, &mut gate, &mut self.panel);
            kernels::linear(&norm_buf, t, mu, None, &mut up, &mut self.panel);
            for i in 0..t * inter {
                gate[i] = silu(gate[i]) * up[i];
            }
            kernels::linear(&gate, t, md, None, &mut proj, &mut self.panel);
            for i in 0..t * d {
                x[i] += proj[i];
            }
        }

        let final_norm = self.store.f32s(self.store.info("enc.norm")?);
        let mut h = vec![0.0f32; t * d];
        rms_norm_rows(&x, t, d, final_norm, self.cfg.rms_norm_eps, &mut h);

        let pd = self.cfg.proj_dim;
        let ln_w = self.store.f32s(self.store.info("head.norm.w")?);
        let ln_b = self.store.f32s(self.store.info("head.norm.b")?);
        let wp = self.store.mat(self.store.info("head.w_p.w")?);
        let wpb = self.store.f32s(self.store.info("head.w_p.b")?);
        let wq = self.store.mat(self.store.info("head.w_q.w")?);
        let wqb = self.store.f32s(self.store.info("head.w_q.b")?);
        let wo = self.store.mat(self.store.info("head.w_o.w")?);
        let wob = self.store.f32s(self.store.info("head.w_o.b")?);
        let mlp0 = self.store.mat(self.store.info("head.cls_mlp.0.w")?);
        let mlp0b = self.store.f32s(self.store.info("head.cls_mlp.0.b")?);
        let mlp3 = self.store.mat(self.store.info("head.cls_mlp.3.w")?);
        let mlp3b = self.store.f32s(self.store.info("head.cls_mlp.3.b")?);

        let span = (enc.pool_end.saturating_sub(enc.pool_start)).max(1);
        let mut pooled = vec![0.0f32; d];
        for r in enc.pool_start..enc.pool_end {
            let row = &h[r * d..(r + 1) * d];
            for i in 0..d {
                pooled[i] += row[i];
            }
        }
        let inv_span = 1.0 / span as f32;
        for v in &mut pooled {
            *v *= inv_span;
        }
        let mut pooled_ln = vec![0.0f32; d];
        kernels::layer_norm(&pooled, 1, d, ln_w, Some(ln_b), 1e-5, &mut pooled_ln);
        let mut v_vec = vec![0.0f32; pd];
        kernels::linear(&pooled_ln, 1, wp, Some(wpb), &mut v_vec, &mut self.panel);
        l2_normalize(&mut v_vec);

        let mut q_ln = vec![0.0f32; d];
        kernels::layer_norm(&h[enc.q_pos * d..(enc.q_pos + 1) * d], 1, d, ln_w, Some(ln_b), 1e-5, &mut q_ln);
        let mut uq = vec![0.0f32; pd];
        kernels::linear(&q_ln, 1, wq, Some(wqb), &mut uq, &mut self.panel);

        let inv_tau = 1.0 / self.cfg.tau;
        let mlp_h = mlp0b.len();
        let mut opt_ln = vec![0.0f32; d];
        let mut u_vec = vec![0.0f32; pd];
        let mut hid = vec![0.0f32; mlp_h];
        let mut mlp_out = vec![0.0f32; 1];
        let mut logits = Vec::with_capacity(enc.opt_pos.len());

        for &op in &enc.opt_pos {
            let ho = &h[op * d..(op + 1) * d];
            kernels::layer_norm(ho, 1, d, ln_w, Some(ln_b), 1e-5, &mut opt_ln);
            kernels::linear(&opt_ln, 1, wo, Some(wob), &mut u_vec, &mut self.panel);
            for i in 0..pd {
                u_vec[i] += uq[i];
            }
            l2_normalize(&mut u_vec);
            let cos: f32 = u_vec.iter().zip(v_vec.iter()).map(|(a, b)| a * b).sum();

            kernels::linear(ho, 1, mlp0, Some(mlp0b), &mut hid, &mut self.panel);
            for z in &mut hid {
                if *z < 0.0 {
                    *z = 0.0;
                }
            }
            kernels::linear(&hid, 1, mlp3, Some(mlp3b), &mut mlp_out, &mut self.panel);
            logits.push(cos * inv_tau + mlp_out[0]);
        }
        Ok(logits)
    }
}

impl crate::runtime::Model for Vela3Engine {
    fn arch(&self) -> &'static str {
        "vela3"
    }
    fn info(&self) -> &Value {
        &self.info
    }
    fn modalities(&self) -> &[Modality] {
        &self.modalities
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }
    fn decide(&mut self, requests: &[Request]) -> Result<Vec<Value>, String> {
        let prepared = crate::runtime::text_requests("vela3", &self.modalities, requests, render_text)?;
        let mut responses = Vec::with_capacity(prepared.len());
        for (state_val, questions_val) in prepared {
            let state_text = render_text(&state_val);
            let state_ids = if state_text.is_empty() { Vec::new() } else { self.tok.encode(&state_text) };
            let q_entries = questions_val
                .as_object()
                .ok_or("vela3: request.questions must be an object")?;
            let mut answers = Vec::with_capacity(q_entries.len());
            let mut total_tokens = 0usize;
            for (qkey, qval) in q_entries {
                let (enc, is_noul) = self.encode_question(&state_ids, qval)?;
                total_tokens += enc.ids.len();
                let logits = self.forward_and_logits(&enc)?;
                let probs = softmax(&logits);
                if is_noul {
                    let yes_idx = enc.names.iter().position(|n| n == "yes").unwrap_or(1);
                    let p_yes = probs[yes_idx] as f64;
                    answers.push((
                        qkey.clone(),
                        Value::Object(vec![
                            ("type".into(), Value::Str("noul".into())),
                            ("noul".into(), Value::Float(p_yes)),
                        ]),
                    ));
                } else {
                    let best = argmax(&probs);
                    let pr_obj = Value::Object(
                        enc.names
                            .iter()
                            .zip(probs.iter())
                            .map(|(n, &p)| (n.clone(), Value::Float(p as f64)))
                            .collect(),
                    );
                    answers.push((
                        qkey.clone(),
                        Value::Object(vec![
                            ("type".into(), Value::Str("choice".into())),
                            ("choice".into(), Value::Str(enc.names[best].clone())),
                            ("probabilities".into(), pr_obj),
                        ]),
                    ));
                }
            }
            responses.push(Value::Object(vec![
                ("answers".into(), Value::Object(answers)),
                ("usage".into(), Value::Object(vec![("total_tokens".into(), Value::Float(total_tokens as f64))])),
            ]));
        }
        Ok(responses)
    }
    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}
