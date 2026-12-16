//! Native, GPU-free JAWS checker for the first bounded Braveheart trial.
//! Only the trusted build supplies the reference. Never execute submitted code.
use braveheart_core::position::Position;
use braveheart_search::{board::Board, nnue::Network};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Read, sync::Arc};

const CONTROL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/reference.bin"));
type Parts = BTreeMap<String, Vec<u8>>;

fn sha(raw: &[u8]) -> String {
    Sha256::digest(raw)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn digest(raw: &[u8]) -> String {
    format!("sha256:{}", sha(raw))
}
// Reject ambiguous records before checking their meaning. Value's default
// parser silently keeps the last duplicate, including nested and escaped keys.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Strict;
        impl<'de> Visitor<'de> for Strict {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON with distinct object keys")
            }
            fn visit_unit<E>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_bool<E>(self, x: bool) -> Result<Unique, E> {
                Ok(Unique(x.into()))
            }
            fn visit_str<E>(self, x: &str) -> Result<Unique, E> {
                Ok(Unique(x.into()))
            }
            fn visit_u64<E>(self, x: u64) -> Result<Unique, E> {
                Ok(Unique(x.into()))
            }
            fn visit_i64<E>(self, x: i64) -> Result<Unique, E> {
                Ok(Unique(x.into()))
            }
            fn visit_f64<E>(self, x: f64) -> Result<Unique, E> {
                Ok(Unique(x.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Unique, A::Error> {
                let mut values = Vec::new();
                while let Some(Unique(item)) = seq.next_element()? {
                    values.push(item);
                }
                Ok(Unique(Value::Array(values)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Unique, A::Error> {
                let mut fields = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if fields.contains_key(&key) {
                        return Err(de::Error::custom("duplicate field"));
                    }
                    fields.insert(key, map.next_value::<Unique>()?.0);
                }
                Ok(Unique(Value::Object(fields)))
            }
        }
        d.deserialize_any(Strict)
    }
}
fn json_data(raw: &[u8]) -> Option<Value> {
    Some(serde_json::from_slice::<Unique>(raw).ok()?.0)
}
fn check(ok: bool) -> Option<()> {
    ok.then_some(())
}
fn file<'a>(parts: &'a Parts, name: &str) -> Option<&'a [u8]> {
    parts.get(name).map(Vec::as_slice)
}
fn valid_hash(v: &Value) -> bool {
    v.as_str()
        .and_then(|s| s.strip_prefix("sha256:"))
        .is_some_and(|h| {
            h.len() == 64
                && h.bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        })
}

struct Control {
    meta: Value,
    data: &'static [u8],
    epsilon: f64,
}

impl Control {
    fn load() -> Option<Self> {
        let end = CONTROL.iter().position(|x| *x == b'\n')?;
        let meta = json_data(&CONTROL[..end])?;
        let epsilon = meta["epsilon"].as_f64()?;
        let d = &meta["descriptor"];
        check(
            valid_hash(&meta["image"])
                && d["project"] == "braveheart-trainer"
                && (d["backend"] == "cuda" || (d["backend"] == "cpu-reference" && epsilon == 0.0))
                && (0.0..=0.00001).contains(&epsilon)
                && d["runtime"]["backend"] == d["backend"],
        )?;
        let data = &CONTROL[end + 1..];
        // A corrupt reference must never look like a successful negative
        // challenge to Worker. Verify the layout before receiving any files.
        check(
            meta["payload"] == digest(data)
                && d["format"] == "braveheart-state-1"
                && d["model"] == "braveheart-nnue-1"
                && d["next"] == 9
                && d["state"].as_object()?.len() == 20
                && d["results"].as_object()?.len() == 37
                && meta["validation"]["points"].as_array()?.len() == 3,
        )?;
        let control = Self {
            meta,
            data,
            epsilon,
        };
        let mut total = 0usize;
        for key in control.meta["descriptor"]["results"].as_object()?.values() {
            let key = key.as_str()?;
            if matches!(
                key,
                "binding/context.json"
                    | "result/result.json"
                    | "result/training.json"
                    | "result/train.log"
                    | "result/losses.txt"
            ) {
                continue;
            }
            let bytes = control.expected(key)?;
            check(!bytes.is_empty())?;
            total = total.checked_add(bytes.len())?;
        }
        check(total == data.len())?;
        Some(control)
    }
    fn expected(&self, key: &str) -> Option<&[u8]> {
        let entry = &self.meta["offsets"][key];
        let start = usize::try_from(entry[0].as_u64()?).ok()?;
        let len = usize::try_from(entry[1].as_u64()?).ok()?;
        self.data.get(start..start.checked_add(len)?)
    }
    fn parts(&self, x: &Value, kind: &str) -> Option<Parts> {
        let roles = self.meta["descriptor"][kind].as_object()?;
        let list = x["Files"].as_array()?;
        check(list.len() == roles.len())?;
        let mut parts = Parts::new();
        let mut remaining = 12 << 20;
        for (i, entry) in list.iter().enumerate() {
            let role = entry["Role"].as_str()?;
            let key = roles.get(role)?.as_str()?;
            let name = format!("part-{i:06}");
            check(entry["Name"] == name && !parts.contains_key(key))?;
            let info = fs::symlink_metadata(&name).ok()?;
            check(
                info.is_file()
                    && info.len() > 0
                    && info.len() <= 1 << 20
                    && info.len() <= remaining
                    && Some(info.len()) == entry["Bytes"].as_u64(),
            )?;
            remaining -= info.len();
            let bytes = fs::read(&name).ok()?;
            check(bytes.len() as u64 == info.len() && digest(&bytes) == entry["SHA256"])?;
            parts.insert(key.to_owned(), bytes);
        }
        Some(parts)
    }
    fn close(&self, a: f64, b: f64) -> Option<()> {
        check(a.is_finite() && b.is_finite() && (a - b).abs() <= self.epsilon)
    }

    // A flat absolute allowance can erase small Adam moments entirely.
    // Require both absolute and relative bounds, preserving every zero.
    fn tensor_close(&self, a: f32, b: f32) -> Option<()> {
        let (a, b) = (f64::from(a), f64::from(b));
        self.close(a, b)?;
        check((a - b).abs() <= self.epsilon * b.abs())
    }

    fn loss(&self, key: &str, actual: &[u8]) -> Option<()> {
        let expected = self.expected(key)?;
        if self.epsilon == 0.0 {
            return check(expected == actual);
        }
        let a = std::str::from_utf8(actual).ok()?;
        let b = std::str::from_utf8(expected).ok()?;
        check(a.lines().count() == b.lines().count())?;
        for (x, y) in a.lines().zip(b.lines()) {
            let (ix, v) = x.rsplit_once(',')?;
            let (iy, w) = y.rsplit_once(',')?;
            check(ix == iy)?;
            let loss = v.parse().ok()?;
            check((0.0..=1.0).contains(&loss))?;
            self.close(loss, w.parse().ok()?)?;
        }
        Some(())
    }

    // Check every labelled float against the independent trajectory. Headers,
    // shapes and tensor order are always exact. Return the raw scoring layout.
    fn tensors(&self, key: &str, data: &[u8]) -> Option<Vec<u8>> {
        let expected = self.expected(key)?;
        check(expected.len() == data.len())?;
        if self.epsilon == 0.0 {
            check(data == expected)?;
        }
        let mut slices = BTreeMap::new();
        let mut at = 0;
        for (name, count) in [("l0b", 128), ("l0w", 98304), ("l1b", 1), ("l1w", 256)] {
            let start = at + 12;
            let end = start + count * 4;
            check(data.get(at..start)? == expected.get(at..start)?)?;
            let buf = data.get(start..end)?;
            if self.epsilon != 0.0 {
                for (a, b) in buf
                    .chunks_exact(4)
                    .zip(expected[start..end].chunks_exact(4))
                {
                    let a = f32::from_le_bytes(a.try_into().ok()?);
                    let b = f32::from_le_bytes(b.try_into().ok()?);
                    check(!key.ends_with("velocity.bin") || a >= 0.0)?;
                    self.tensor_close(a, b)?;
                }
            }
            slices.insert(name, buf);
            at = end;
        }
        check(at == data.len())?;
        Some([slices["l0w"], slices["l0b"], slices["l1w"], slices["l1b"]].concat())
    }
    fn optimizer(&self, parts: &Parts, base: &str) -> Option<Vec<u8>> {
        let mut weights = None;
        for name in ["weights", "momentum", "velocity"] {
            let k = format!("{base}/optimiser_state/{name}.bin");
            let raw = self.tensors(&k, file(parts, &k)?)?;
            if name == "weights" {
                weights = Some(raw)
            }
        }
        let log = format!("{base}/log.txt");
        self.loss(&log, file(parts, &log)?)?;
        weights
    }

    fn checkpoint(
        &self,
        parts: &Parts,
        base: &str,
        prior: Option<&str>,
        campaign: &str,
        attempt: u64,
    ) -> Option<Value> {
        let name = format!("{base}/checkpoint.json");
        let encoded = file(parts, &name)?;
        let actual = json_data(encoded)?;
        // Producer checkpoint.json is canonical pretty JSON. Duplicate
        // keys and noncanonical encodings must fail even if re-hashed.
        check(serde_json::to_vec_pretty(&actual).ok()? == encoded)?;
        let mut expected = json_data(self.expected(&name)?)?;
        let runtime = &self.meta["descriptor"]["runtime"];
        expected["binding"]["trainer_sha256"] = runtime["files"]["braveheart-trainer"].clone();
        expected["binding"]["backend"] = runtime["backend"].clone();
        expected["binding"]["campaign"] = json!(campaign);
        expected["attempt"] = json!(attempt);
        if let Some(prev) = prior {
            let previous = file(parts, &format!("{prev}/checkpoint.json"))?;
            expected["parent_sha256"] = json!(sha(previous));
            check(
                file(parts, &format!("{base}/log.txt"))?
                    .starts_with(file(parts, &format!("{prev}/log.txt"))?),
            )?;
        }
        for (rel, member) in expected["files"].as_object_mut()? {
            let raw = file(parts, &format!("{base}/{rel}"))?;
            *member = json!({"bytes":raw.len(),"sha256":sha(raw)});
        }
        check(actual == expected)?;
        let weights = self.optimizer(parts, base)?;
        check(file(parts, &format!("{base}/raw.bin"))? == weights)?;
        for (n, src) in [(4, "parent"), (8, "state")] {
            let k = format!("{base}/history/{n}.bin");
            if let Some(history) = file(parts, &k) {
                check(history == file(parts, &format!("{src}/raw.bin"))?)?;
            }
        }
        let qkey = format!("{base}/quantised.bin");
        let q = file(parts, &qkey)?;
        let original = self.expected(&qkey)?;
        check(
            q.len() == original.len()
                && q.get(weights.len() / 2..)? == original.get(weights.len() / 2..)?,
        )?;
        for (n, (w, v)) in weights.chunks_exact(4).zip(q.chunks_exact(2)).enumerate() {
            let scale = match n {
                0..98432 => 255.,
                98432..98688 => 64.,
                _ => 16320.,
            };
            let f = f32::from_le_bytes(w.try_into().ok()?);
            let value = (f * scale).round();
            check(value == f32::from(i16::from_le_bytes(v.try_into().ok()?)))?;
        }
        Some(actual)
    }

    fn inspect(&self, x: &Value) -> Option<Value> {
        let d = &self.meta["descriptor"];
        check(
            x["Project"] == d["project"]
                && x["Image"] == self.meta["image"]
                && valid_hash(&x["Plan"]),
        )?;
        let restore = x["Kind"] == "restore";
        if restore {
            check(x["Format"] == d["format"] && x["Step"] == 8 && x.get("Config")?.is_null())?;
        } else {
            check(
                x["Kind"] == "model"
                    && x["Format"] == d["model"]
                    && x["Config"] == d["config"]
                    && x["Step"] == 0,
            )?;
        }
        let parts = self.parts(x, if restore { "state" } else { "results" })?;
        let manifest = json_data(file(&parts, "state/checkpoint.json")?)?;
        let campaign = manifest["binding"]["campaign"].as_str()?;
        check(
            !campaign.is_empty()
                && campaign.len() <= 128
                && campaign.as_bytes()[0].is_ascii_alphanumeric()
                && campaign
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)),
        )?;
        let scope = file(&parts, "binding/context.json")?;
        check(
            json_data(scope)?
                == json!({
                    "Project":x["Project"],"Operation":campaign,"Ordinal":1,"Plan":x["Plan"],"Image":x["Image"]
                }),
        )?;
        self.checkpoint(&parts, "parent", None, campaign, 1)?;
        let state = self.checkpoint(&parts, "state", Some("parent"), campaign, 1)?;
        self.optimizer(&parts, "next")?;
        if restore {
            let mut values = vec![
                sha(scope),
                state["next"]["batch_sha256"].as_str()?.to_owned(),
                state["next"]["learning_rate_bits"].as_u64()?.to_string(),
            ];
            for suffix in [
                "optimiser_state/weights.bin",
                "optimiser_state/momentum.bin",
                "optimiser_state/velocity.bin",
                "log.txt",
            ] {
                values.push(sha(file(&parts, &format!("next/{suffix}"))?));
            }
            return Some(json!({"Next":9,"Reference":digest(values.join("\n").as_bytes())}));
        }
        self.model(x, &parts, campaign)?;
        Some(json!({}))
    }
}

impl Control {
    fn model(&self, x: &Value, parts: &Parts, campaign: &str) -> Option<()> {
        let record = json_data(file(parts, "result/training.json")?)?;
        let ordinal = record["managed"]["Ordinal"].as_u64()?;
        check(
            record.as_object()?.len() == 11
                && matches!(ordinal, 1 | 2)
                && record["managed"]
                    == json!({
            "Project":x["Project"],"Operation":campaign,"Ordinal":ordinal,"Plan":x["Plan"],"Image":x["Image"]}),
        )?;
        let terminal = self.checkpoint(parts, "terminal", Some("state"), campaign, ordinal)?;
        let runtime = &self.meta["descriptor"]["runtime"];
        let model = file(parts, "result/net.nnue")?;
        check(
            model == file(parts, "terminal/quantised.bin")?
                && file(parts, "result/losses.txt")? == file(parts, "terminal/log.txt")?
                && file(parts, "result/split.json")? == self.expected("result/split.json")?
                && record["binding"] == terminal["binding"]
                && record["net_id"] == terminal["binding"]["net_id"]
                && record["engine_sha256"] == runtime["files"]["nnue-eval"]
                && record["engine_pin"] == runtime["engine"]
                && record["checkpoint_sha256"] == sha(file(parts, "terminal/checkpoint.json")?)
                && record["schema"] == "braveheart-managed-training/1"
                && record["check_passed"] == true
                && record["net_sha256"] == sha(model),
        )?;
        let mut files = serde_json::Map::new();
        for name in [
            "net.nnue",
            "training.json",
            "split.json",
            "losses.txt",
            "train.log",
            "eval_check.json",
            "val_losses.txt",
        ] {
            let data = file(parts, &format!("result/{name}"))?;
            files.insert(name.into(), json!({"sha256":sha(data),"bytes":data.len()}));
        }
        check(
            json_data(file(parts, "result/result.json")?)?
                == json!({
            "schema":"braveheart-managed-result/1","candidate":false,"files":files}),
        )?;
        let log = std::str::from_utf8(file(parts, "result/train.log")?).ok()?;
        let end = format!(
            "checkpoint committed superbatch=12 sha256={}",
            sha(file(parts, "terminal/checkpoint.json")?)
        );
        let verb = if ordinal == 2 {
            "verified load"
        } else {
            "checkpoint committed"
        };
        let start = format!(
            "{verb} superbatch=8 sha256={}",
            sha(file(parts, "state/checkpoint.json")?)
        );
        let mut markers = log.lines().filter(|line| {
            line.starts_with("checkpoint committed")
                || line.starts_with("verified load")
                || line.starts_with("managed update ready")
        });
        if ordinal == 1 {
            let parent = format!(
                "checkpoint committed superbatch=4 sha256={}",
                sha(file(parts, "parent/checkpoint.json")?)
            );
            check(markers.next()? == parent)?;
        }
        check(
            markers.next()? == start
                && markers.next()? == "managed update ready superbatch=9 batch=0"
                && markers.next()? == end
                && markers.next().is_none(),
        )?;
        // The terminal loss history must extend this exact post-restore
        // witness, even when a CUDA comparison allows numerical differences.
        let tail = file(parts, "terminal/log.txt")?.strip_prefix(file(parts, "state/log.txt")?)?;
        check(tail.starts_with(file(parts, "next/log.txt")?))?;
        self.scores(&record["validation"], file(parts, "result/val_losses.txt")?)?;
        self.engine(
            model,
            file(parts, "result/eval_check.json")?,
            record["check"].as_str()?,
        )
    }
    fn scores(&self, v: &Value, raw: &[u8]) -> Option<()> {
        let mut actual = v.clone();
        let expected = &self.meta["validation"];
        actual.as_object_mut()?.remove("seconds")?.as_u64()?;
        let mut lines = std::str::from_utf8(raw).ok()?.lines();
        check(lines.next()? == "superbatch,train_loss_sample,val_loss")?;
        let points = actual["points"].as_array_mut()?;
        check(points.len() == 3)?;
        for (i, row) in points.iter_mut().enumerate() {
            let mut cols = lines.next()?.split(',');
            check(cols.next()?.parse::<u64>().ok()? == row["superbatch"].as_u64()?)?;
            for key in ["train_loss_sample", "val_loss"] {
                let value = cols.next()?.parse::<f64>().ok()?;
                check(value == row[key].as_f64()?)?;
                self.close(value, expected["points"][i][key].as_f64()?)?;
                row[key] = expected["points"][i][key].clone();
            }
            check(cols.next().is_none())?;
        }
        let diff = actual["scorer_max_diff_cp"].as_f64()?;
        check(
            (0.0..=0.5).contains(&diff)
                && (diff - expected["scorer_max_diff_cp"].as_f64()?).abs() <= self.epsilon * 400.0,
        )?;
        actual["scorer_max_diff_cp"] = expected["scorer_max_diff_cp"].clone();
        check(lines.next().is_none() && actual == *expected)
    }
    fn engine(&self, net: &[u8], checks: &[u8], summary: &str) -> Option<()> {
        let entries = json_data(checks)?;
        let expected = json_data(self.expected("result/eval_check.json")?)?;
        let rows = entries.as_array()?;
        check(rows.len() == 4 && expected.as_array()?.len() == rows.len())?;
        braveheart_core::attacks::init();
        let network = Arc::new(Network::from_bytes(net).ok()?);
        let mut sum = 0.;
        let mut worst = 0f64;
        for (row, control) in rows.iter().zip(expected.as_array()?) {
            let fen = control["fen"].as_str()?;
            let want = row["trainer_cp"].as_f64()?;
            check(
                row.as_object()?.len() == 2
                    && row["fen"] == fen
                    && (want - control["trainer_cp"].as_f64()?).abs() <= self.epsilon * 400.,
            )?;
            let mut board = Board::from_position(Position::from_fen(fen).ok()?);
            board.set_network(Some(network.clone()));
            let diff = (f64::from(board.evaluate()) - want).abs();
            check(diff <= 50f64.max(0.05 * want.abs()))?;
            sum += diff;
            worst = worst.max(diff);
        }
        let mean = sum / rows.len() as f64;
        check(
            mean <= 20.
                && summary
                    == format!(
                        "nnue-eval: 4 positions; engine against trainer: mean |diff| {mean:.2} cp (bar 20), max {worst:.2} cp; beyond max(50 cp, 5%): 0"
                    ),
        )
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let control = Control::load().ok_or("missing or invalid trusted inspector reference")?;
    let mut raw = Vec::new();
    std::io::stdin().take((1 << 20) + 1).read_to_end(&mut raw)?;
    if raw.len() > 1 << 20 {
        return Err("oversized inspection request".into());
    }
    let request = json_data(&raw).ok_or("invalid inspection request")?;
    // The readiness probe expects a negative verdict. An installation
    // mismatch must be a process failure, never a successful negative.
    if request["Project"] != control.meta["descriptor"]["project"]
        || request["Image"] != control.meta["image"]
        || !valid_hash(&request["Plan"])
    {
        return Err("foreign inspection target".into());
    }
    let mut reply = if let Some(mut verdict) = control.inspect(&request) {
        verdict["Loaded"] = json!(true);
        verdict["Compatible"] = json!(true);
        verdict
    } else {
        json!({"Rejected":true})
    };
    reply["Digest"] = json!(digest(&raw));
    println!("{reply}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_conflicting_and_escaped_duplicate_fields() {
        assert!(json_data(br#"{"a":[{"candidate":true,"can\u0064idate":false}]}"#).is_none());
        assert!(json_data(br#"{"points":[{"x":1},{"x":2}]}"#).is_some());
    }

    #[test]
    fn numeric_limits_do_not_relax_loss_indices_or_accept_nonfinite_values() {
        let mut control = Control {
            meta: json!({"offsets":{"log":[0,8]}}),
            data: b"9,0,0.5\n",
            epsilon: 0.,
        };
        assert!(control.loss("log", b"9,0,0.50\n").is_none());
        control.epsilon = 0.00001;
        assert!(control.loss("log", b"9,0,0.500001\n").is_some());
        for sample in ["9,1,0.5\n", "9,0,NaN\n", "9,0,inf\n", "9,0,0.501\n", ""] {
            assert!(control.loss("log", sample.as_bytes()).is_none());
        }
    }

    #[test]
    fn tensor_limits_preserve_headers_sign_and_dimensions() {
        const LEN: usize = 4 * 12 + 98689 * 4;
        const KEY: &str = "next/optimiser_state/velocity.bin";
        let control = Control {
            meta: json!({"offsets":{(KEY):[0,LEN]}}),
            data: &[0; LEN],
            epsilon: 0.00001,
        };
        assert!(control.tensor_close(1.000001e-9, 1.0e-9).is_some());
        assert!(control.tensor_close(0., 1.0e-9).is_none());
        assert!(control.tensor_close(-1.0e-9, 1.0e-9).is_none());
        let mut sample = vec![0; LEN];
        assert!(control.tensors(KEY, &sample[..LEN - 1]).is_none());
        sample[1] = 1;
        assert!(control.tensors(KEY, &sample).is_none());
        sample[1] = 0;
        for (v, ok) in [
            (0f32, true),
            (0.000001, false),
            (-0.000001, false),
            (1., false),
            (f32::NAN, false),
        ] {
            sample[12..16].copy_from_slice(&v.to_le_bytes());
            assert_eq!(control.tensors(KEY, &sample).is_some(), ok);
        }
    }
}
