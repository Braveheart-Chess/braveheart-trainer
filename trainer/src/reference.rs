//! Deterministic, feature-gated CPU arithmetic for the 128x1x1 restore test.
//! Bullet's no-backend runtime can transfer optimizer buffers, but cannot
//! execute kernels. Never use the reference as hardware qualification.
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use bullet_lib::{
    game::inputs::{Chess768, SparseInputType},
    nn::{
        ExecutionContext,
        optimiser::{AdamWOptimiser, AdamWParams, Optimiser},
    },
    value::loader::DirectSequentialDataLoader,
};
use bullet_trainer::reader::DataReader;
use bulletformat::{BulletFormat, ChessBoard};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{
    checkpoint::{Result, Schedule, Shape, Tensors, hex},
    sigmoid,
};

const H: usize = 128;
const PARTS: [&str; 3] = ["weights.bin", "momentum.bin", "velocity.bin"];

pub struct Reference {
    weights: Tensors,
    momentum: Tensors,
    velocity: Tensors,
    transfer: PathBuf,
    updates: File,
}

fn labelled(tensors: &Tensors) -> Vec<u8> {
    let mut buf = Vec::new();
    for (name, values) in tensors {
        buf.extend(name.as_bytes());
        buf.push(b'\n');
        buf.extend(values.len().to_le_bytes());
        for v in values {
            buf.extend(v.to_le_bytes());
        }
    }
    buf
}

impl Reference {
    pub fn load(dir: &Path, shape: Shape, root: &Path) -> Result<Self> {
        let opt = dir.join("optimiser_state");
        let transfer = root.join(".pending/reference");
        fs::create_dir(&transfer)?;
        Ok(Self {
            weights: shape.read(&opt.join(PARTS[0]))?,
            momentum: shape.read(&opt.join(PARTS[1]))?,
            velocity: shape.read(&opt.join(PARTS[2]))?,
            transfer,
            updates: File::create_new(root.join("updates.jsonl"))?,
        })
    }

    fn forward(&self, board: &ChessBoard) -> ([f32; 2 * H], f32) {
        let mut x = [0.; 2 * H];
        x[..H].copy_from_slice(&self.weights["l0b"]);
        x[H..].copy_from_slice(&self.weights["l0b"]);
        let w = &self.weights["l0w"];
        Chess768.map_features(board, |us, them| {
            for i in 0..H {
                x[i] += w[us * H + i];
                x[H + i] += w[them * H + i];
            }
        });
        let mut out = self.weights["l1b"][0];
        for (v, w) in x.iter().zip(&self.weights["l1w"]) {
            out += v.clamp(0., 1.).powi(2) * w;
        }
        (x, out)
    }

    pub fn predict(&self, board: &ChessBoard) -> f32 {
        self.forward(board).1
    }

    fn update(&mut self, batch: &[ChessBoard], wdl: f32, scale: f32, lr: f32) -> f32 {
        let mut grad: Tensors = self
            .weights
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.; v.len()]))
            .collect();
        let mut loss = 0.;
        for b in batch {
            let (x, out) = self.forward(b);
            let target =
                wdl * f32::from(b.result) / 2. + (1. - wdl) * sigmoid(f32::from(b.score) / scale);
            let y = sigmoid(out);
            let error = y - target;
            loss += error * error;
            let d = 2. * error * y * (1. - y);
            grad.get_mut("l1b").unwrap()[0] += d;
            let mut dx = [0.; 2 * H];
            for (i, g) in grad.get_mut("l1w").unwrap().iter_mut().enumerate() {
                *g += d * x[i].clamp(0., 1.).powi(2);
                if x[i] > 0. && x[i] < 1. {
                    dx[i] = d * self.weights["l1w"][i] * 2. * x[i];
                }
            }
            for (i, g) in grad.get_mut("l0b").unwrap().iter_mut().enumerate() {
                *g += dx[i] + dx[H + i];
            }
            let g = grad.get_mut("l0w").unwrap();
            Chess768.map_features(b, |us, them| {
                for i in 0..H {
                    g[us * H + i] += dx[i];
                    g[them * H + i] += dx[H + i];
                }
            });
        }
        // The pinned Bullet AdamW uses uncorrected moments and decoupled decay.
        let p = AdamWParams::default();
        for (id, weights) in &mut self.weights {
            let m = self.momentum.get_mut(id).unwrap();
            let v = self.velocity.get_mut(id).unwrap();
            let g = &grad[id];
            for (i, w) in weights.iter_mut().enumerate() {
                let d = g[i] / batch.len() as f32;
                m[i] = p.beta1 * m[i] + (1. - p.beta1) * d;
                v[i] = p.beta2 * v[i] + (1. - p.beta2) * d * d;
                *w = (*w * (1. - p.decay * lr) - lr * m[i] / (v[i].sqrt() + 1e-8))
                    .clamp(p.min_weight, p.max_weight);
            }
        }
        loss / batch.len() as f32
    }

    pub fn advance(
        &mut self,
        schedule: &Schedule,
        loader: &DirectSequentialDataLoader,
        dir: &Path,
        optimiser: &mut Optimiser<ExecutionContext, AdamWOptimiser>,
    ) -> Result<()> {
        fs::create_dir(dir)?;
        let mut log = File::create_new(dir.join("log.txt"))?;
        let steps = schedule.steps;
        let mut sb = steps.start_superbatch;
        let mut batch = 0;
        let mut data = Vec::new();
        let mut sum = 0.;
        let mut count = 0;
        let mut failure = None;
        let mut process = |chunk: &[ChessBoard]| -> Result<bool> {
            for record in chunk {
                data.push(*record);
                if data.len() != steps.batch_size {
                    continue;
                }
                let lr = schedule.lr(batch, sb);
                let loss = self.update(&data, schedule.wdl(batch, sb), schedule.eval_scale, lr);
                let parts = [&self.weights, &self.momentum, &self.velocity]
                    .map(|t| hex(&Sha256::digest(labelled(t))));
                writeln!(
                    self.updates,
                    "{}",
                    json!({
                        "superbatch":sb,"batch":batch,"learning_rate_bits":lr.to_bits(),
                        "batch_sha256":hex(&Sha256::digest(ChessBoard::as_bytes_slice(&data))),
                        "loss_bits":loss.to_bits(),"state_sha256":parts,
                    })
                )?;
                // Only the synthetic CPU backend participates in this handshake.
                // Freeze at the first update after a save until the launcher has
                // received the guard's acknowledgement. EOF is never permission.
                if batch == 0 && sb == 9 && std::env::var_os("BRAVEHEART_TRANSFER_ACK").is_some() {
                    println!("awaiting guard at superbatch 9");
                    std::io::stdout().flush()?;
                    let mut reply = String::new();
                    std::io::stdin().read_line(&mut reply)?;
                    if reply != "committed\n" {
                        return Err("missing guard acknowledgement".into());
                    }
                }
                sum += loss;
                count += 1;
                if batch.is_multiple_of(32) || batch + 1 == steps.batches_per_superbatch {
                    writeln!(log, "{sb},{batch},{}", sum / count as f32)?;
                    sum = 0.;
                    count = 0;
                }
                data.clear();
                batch += 1;
                if batch == steps.batches_per_superbatch {
                    batch = 0;
                    sb += 1;
                    if sb > steps.end_superbatch {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        };
        loader.read_chunks(
            steps.start_batch() * steps.batch_size,
            |chunk| match process(chunk) {
                Ok(stop) => stop,
                Err(err) => {
                    failure = Some(err);
                    true
                }
            },
        );
        if let Some(e) = failure {
            return Err(e);
        }
        if sb != steps.end_superbatch + 1 {
            return Err("incomplete reference stream".into());
        }
        for (name, tensors) in PARTS
            .iter()
            .zip([&self.weights, &self.momentum, &self.velocity])
        {
            fs::write(self.transfer.join(name), labelled(tensors))?;
        }
        // The same Bullet optimizer subsequently writes the checkpoint, raw
        // weights and quantized engine file on both paths.
        optimiser
            .load_from_checkpoint(self.transfer.to_str().ok_or("invalid transfer path")?)
            .map_err(|e| format!("loading reference optimizer: {e:?}").into())
    }
}
