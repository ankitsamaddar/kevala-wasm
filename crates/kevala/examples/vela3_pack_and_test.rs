use kevala::content::Request;
use kevala::json::Value;
use kevala::runtime;
use kevala::store::AlignedBuf;
use kevala::vela3::convert::{convert, Options};
use std::fs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("both");
    let meta_dir = args.get(2).map(|s| s.as_str()).unwrap_or("../vela_meta");
    let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("../vela3.1-pico-150m-q8.kevala");

    if mode == "convert" || mode == "both" {
        let t0 = Instant::now();
        let st = fs::read(format!("{meta_dir}/model.safetensors")).expect("read model.safetensors");
        let cfg = fs::read_to_string(format!("{meta_dir}/config.json")).expect("read config.json");
        let tok = fs::read_to_string(format!("{meta_dir}/tokenizer.json")).expect("read tokenizer.json");
        let model_meta = Value::Object(vec![
            ("name".into(), Value::Str("vela3.1-pico-150m".into())),
            ("source".into(), Value::Str("vllm-sr/vela3.1-pico-150m".into())),
            ("license".into(), Value::Str("Apache-2.0".into())),
            ("quant".into(), Value::Str("q8".into())),
            ("block".into(), Value::Float(32.0)),
        ]);
        let opt = Options { block: 32, q8: true, model: model_meta };
        let pack = convert(&st, &cfg, &tok, &opt).expect("convert vela3");
        fs::write(out_path, &pack).expect("write .kevala pack");
        println!(
            "Converted {out_path}: {:.2} MiB ({} bytes) in {:.2}s",
            pack.len() as f64 / (1024.0 * 1024.0),
            pack.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    if mode == "test" || mode == "both" {
        let bytes = fs::read(out_path).expect("read .kevala pack");
        let t0 = Instant::now();
        let mut model = runtime::load(AlignedBuf::from_slice(&bytes)).expect("load .kevala pack");
        println!("Loaded arch={} in {:.2}ms", model.arch(), t0.elapsed().as_secs_f64() * 1000.0);

        let req_json = r#"{
            "state": "I was charged twice for my subscription last Tuesday and need a refund immediately.",
            "questions": {
                "intent": {
                    "type": "choice",
                    "instructions": "Which team should handle this customer request?",
                    "criteria": {
                        "billing": "Payments, invoices, double charges, and refunds.",
                        "technical": "Bugs, crashes, API errors, and outages.",
                        "sales": "Pricing, enterprise plans, and demos."
                    }
                },
                "urgent": {
                    "type": "noul",
                    "instructions": "Does the customer request an immediate refund?"
                }
            }
        }"#;
        let req_val = Value::parse(req_json).expect("parse request json");
        let req = Request::parse(&req_val).expect("parse Request");
        let t1 = Instant::now();
        let res = model.decide(&[req]).expect("decide");
        println!("Inference took {:.1}ms", t1.elapsed().as_secs_f64() * 1000.0);
        println!("{}", res[0].to_json());
    }
}
