//! Opt-in, local checkpoint protocol. The supplying supervisor owns the
//! trusted manifest digest and the read-only prepared input directory.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use bullet_lib::{
    game::{inputs::SparseInputType, outputs::OutputBuckets},
    nn::optimiser::AdamWOptimiser,
    trainer::{
        schedule::{TrainingSchedule, lr::StepLR, wdl::ConstantWDL},
        settings::LocalSettings,
    },
    value::{ValueTrainer, loader::DirectSequentialDataLoader},
};
use bullet_trainer::reader::DataReader;
use bulletformat::{BulletFormat, ChessBoard};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{RECORD, get};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub type Schedule = TrainingSchedule<StepLR, ConstantWDL>;
pub type Tensors = BTreeMap<String, Vec<f32>>;
type Flags = BTreeMap<String, String>;

const OPT: &str = "optimiser_state";
const STATE: [&str; 5] = [
    "optimiser_state/weights.bin",
    "optimiser_state/momentum.bin",
    "optimiser_state/velocity.bin",
    "raw.bin",
    "quantised.bin",
];

#[derive(Clone, Copy)]
pub struct Shape {
    pub hidden: usize,
    pub buckets: usize,
    pub kings: usize,
}

impl Shape {
    fn tensors(self) -> BTreeMap<&'static str, usize> {
        let h = self.hidden;
        let mut sizes = BTreeMap::from([
            ("l0b", h),
            ("l0w", 768 * h * self.kings),
            ("l1b", self.buckets),
            ("l1w", 2 * h * self.buckets),
        ]);
        if self.kings > 1 {
            sizes.insert("l0f", 768 * h);
        }
        sizes
    }

    // Bullet's loader accepts incomplete maps. Check every id, length and
    // value before giving it any bytes, including the two independent moments.
    pub fn read(self, path: &Path) -> Result<Tensors> {
        let sizes = self.tensors();
        let length: usize = sizes.values().map(|n| 4 + size_of::<usize>() + n * 4).sum();
        if path.metadata()?.len() != length as u64 {
            return Err(format!("incomplete tensor inventory in {}", path.display()).into());
        }
        let mut file = File::open(path)?;
        let mut result = BTreeMap::new();
        for (id, size) in sizes {
            let mut label = [0; 4];
            let mut count = [0; size_of::<usize>()];
            file.read_exact(&mut label)?;
            file.read_exact(&mut count)?;
            if label != format!("{id}\n").as_bytes() || usize::from_le_bytes(count) != size {
                return Err(
                    format!("wrong tensor or length for {id} in {}", path.display()).into(),
                );
            }
            let mut bytes = vec![0; size * 4];
            file.read_exact(&mut bytes)?;
            let values: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect();
            let velocity = path.ends_with("velocity.bin");
            if values
                .iter()
                .any(|x| !x.is_finite() || (velocity && *x < 0.0))
            {
                return Err(format!("invalid {id} tensor in {}", path.display()).into());
            }
            result.insert(id.into(), values);
        }
        Ok(result)
    }

    fn validate(self, dir: &Path) -> Result<()> {
        let weights = self.read(&dir.join(STATE[0]))?;
        self.read(&dir.join(STATE[1]))?;
        self.read(&dir.join(STATE[2]))?;
        let mut raw = Sha256::new();
        for id in ["l0w", "l0b", "l1w", "l1b", "l0f"] {
            if let Some(values) = weights.get(id) {
                for value in values {
                    raw.update(value.to_le_bytes());
                }
            }
        }
        if hex(&raw.finalize()) != hash(&dir.join("raw.bin"))? {
            return Err("scoring weights differ from optimizer weights".into());
        }
        let total = self.tensors().values().sum::<usize>();
        if dir.join("quantised.bin").metadata()?.len() != (2 * total).next_multiple_of(64) as u64 {
            return Err("incomplete quantized weights".into());
        }
        Ok(())
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash(path: &Path) -> Result<String> {
    if !path.symlink_metadata()?.is_file() {
        return Err(format!("expected regular file {}", path.display()).into());
    }
    let mut h = super::HashingWriter {
        inner: std::io::sink(),
        hash: Sha256::new(),
    };
    std::io::copy(&mut File::open(path)?, &mut h)?;
    Ok(hex(&h.hash.finalize()))
}

fn revision(package: &str) -> Result<&'static str> {
    let header = format!("name = \"{package}\"");
    let revision = include_str!("../Cargo.lock")
        .split("[[package]]")
        .find(|section| section.lines().any(|line| line == header))
        .and_then(|section| {
            section
                .lines()
                .find(|line| line.starts_with("source = \"git+"))
        })
        .and_then(|line| line.rsplit_once('#'))
        .and_then(|(_, rev)| rev.strip_suffix('"'))
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("missing git revision for {package}"))?;
    Ok(revision)
}

fn digest(s: &Value) -> bool {
    s.as_str().is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}

fn prepared(dir: &Path) -> Result<(Value, usize)> {
    for name in ["split.json", "train.data", "val.data", "check.fens"] {
        if !dir.join(name).symlink_metadata()?.is_file() {
            return Err(format!("expected regular prepared file {name}").into());
        }
    }
    let mut split: Value = serde_json::from_slice(&fs::read(dir.join("split.json"))?)?;
    let fields = split.as_object_mut().ok_or("invalid prepared split")?;
    // Only these fields vary when the same selection is prepared elsewhere.
    fields.remove("seconds");
    fields.remove("source");
    if split["schema"] != "rusty-chess-prepared/1"
        || split["format"] != format!("bulletformat 1.8.0 ChessBoard, {RECORD} bytes per record")
        || split["workers"]["train"].as_u64().unwrap_or(0) == 0
        || !digest(&split["train_workers_sha256"])
        || !split["val_workers"].as_array().is_some_and(|workers| {
            !workers.is_empty()
                && workers
                    .iter()
                    .all(|v| v.as_str().is_some_and(|w| !w.is_empty()))
                && workers
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == workers.len()
                && split["workers"]["val"].as_u64() == Some(workers.len() as u64)
        })
        || !split["split_seed"].is_u64()
        || !split["shuffle_seed"].is_u64()
    {
        return Err("missing split membership or seeds".into());
    }
    for name in ["train", "val"] {
        let count = split["records"][name]
            .as_u64()
            .ok_or("missing record count")?;
        let key = format!("{name}.data");
        let path = dir.join(&key);
        if count == 0
            || count.checked_mul(RECORD as u64) != Some(path.metadata()?.len())
            || split["sha256"][&key] != hash(&path)?
        {
            return Err(format!("prepared {key} count or hash mismatch").into());
        }
    }
    let checks = dir.join("check.fens");
    let count = fs::read_to_string(&checks)?
        .lines()
        .filter(|s| !s.is_empty())
        .count();
    if count == 0 || split["check_fens"].as_u64() != Some(count as u64) {
        return Err("missing or incomplete held-out checks".into());
    }
    let records = usize::try_from(split["records"]["train"].as_u64().unwrap())?;
    Ok((
        json!({"split":split, "check_fens_sha256":hash(&checks)?}),
        records,
    ))
}

fn next_batch(path: &Path, offset: usize, count: usize) -> Result<String> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start((offset * RECORD) as u64))?;
    let mut bytes = count.checked_mul(RECORD).ok_or("invalid batch size")? as u64;
    let mut h = super::HashingWriter {
        inner: std::io::sink(),
        hash: Sha256::new(),
    };
    while bytes > 0 {
        let n = std::io::copy(&mut Read::by_ref(&mut file).take(bytes), &mut h)?;
        if n == 0 {
            return Err("empty training data".into());
        }
        bytes -= n;
        if bytes > 0 {
            file.rewind()?;
        }
    }
    Ok(hex(&h.hash.finalize()))
}

// The manifest predicts the next bytes using a file seek. On restore, check
// the actual Bullet reader at the absolute offset, including a wrapped batch.
fn check_reader(
    loader: &impl DataReader<ChessBoard>,
    skip: usize,
    mut count: usize,
    expected: &Value,
) -> Result<()> {
    let mut h = Sha256::new();
    loader.read_chunks(skip, |chunk| {
        let take = count.min(chunk.len());
        h.update(ChessBoard::as_bytes_slice(&chunk[..take]));
        count -= take;
        count == 0
    });
    if count != 0 || hex(&h.finalize()) != *expected {
        return Err("Bullet reader disagrees with the committed next batch".into());
    }
    Ok(())
}

fn validate_log(history: &str, done: usize, batches: usize) -> Result<()> {
    let mut rows = history.lines();
    for sb in 1..=done {
        for batch in (0..batches)
            .step_by(32)
            .chain((!(batches - 1).is_multiple_of(32)).then_some(batches - 1))
        {
            let Some(loss) = rows
                .next()
                .and_then(|line| line.strip_prefix(&format!("{sb},{batch},")))
            else {
                return Err("missing or reordered loss history".into());
            };
            if !loss.parse::<f32>()?.is_finite() {
                return Err("invalid loss".into());
            }
        }
    }
    if rows.next().is_some() || !history.ends_with('\n') {
        return Err("invalid loss history length".into());
    }
    Ok(())
}

fn safe_name(s: &str) -> bool {
    s.len() <= 128
        && s.starts_with(|c: char| c.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn output_parent(root: &Path) -> Result<PathBuf> {
    let parent = root.parent().ok_or("missing output directory name")?;
    Ok(if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    }
    .canonicalize()?)
}

fn separate_output(root: &Path, input: &Path) -> Result<()> {
    if output_parent(root)?.starts_with(input.canonicalize()?) {
        return Err("attempt output would modify a read-only input".into());
    }
    Ok(())
}

// A single-batch call retains the absolute superbatch for StepLR and WDL.
// Rebase its reader to the original three-batch schedule. No sample is replayed.
#[derive(Clone)]
struct Segment {
    loader: DirectSequentialDataLoader,
    batch: Option<usize>,
}

impl DataReader<ChessBoard> for Segment {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, skip: usize, f: F) {
        let offset = match self.batch {
            None => skip,
            Some(index) => {
                assert_eq!(skip, 8 * 8);
                (8 * 3 + index) * 8
            }
        };
        self.loader.read_chunks(offset, f);
    }
}

fn handoff() -> Result<()> {
    // GPU progress output may end with a carriage return. Frame the marker.
    println!("\nmanaged update ready superbatch=9 batch=0");
    std::io::stdout().flush()?;
    let mut reply = String::new();
    std::io::stdin().read_line(&mut reply)?;
    if reply != "committed\n" {
        return Err("missing managed acknowledgement".into());
    }
    Ok(())
}

pub struct Campaign {
    root: PathBuf,
    completed: usize,
    stop: usize,
    attempt: u64,
    schedule: Schedule,
    binding: Value,
    shape: Shape,
    train_file: PathBuf,
    records: usize,
    parent: Option<String>,
}

impl Campaign {
    pub fn open(
        flags: &Flags,
        data: &Path,
        settings: &LocalSettings<'_>,
        schedule: &Schedule,
        shape: Shape,
        val_positions: usize,
        finalize: bool,
    ) -> Result<Option<Self>> {
        let required = [
            "campaign",
            "attempt",
            "resume",
            "resume-sha256",
            "stop-after",
            "backend",
        ];
        if !finalize && !required.iter().any(|k| flags.contains_key(*k)) {
            return Ok(None);
        }
        let campaign: String = get(flags, "campaign", None)?;
        let attempt: u64 = get(flags, "attempt", None)?;
        let end = schedule.steps.end_superbatch;
        let stop: usize = get(flags, "stop-after", Some(end))?;
        if !safe_name(&schedule.net_id)
            || !safe_name(&campaign)
            || attempt == 0
            || !flags.contains_key("out")
        {
            return Err("supply a safe net ID, campaign, positive attempt and fresh --out".into());
        }
        if stop == 0 || stop > end || !schedule.should_save(stop) || finalize && stop != end {
            return Err(
                "--stop-after must be a scheduled checkpoint within the original run".into(),
            );
        }
        let backend = if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "metal") {
            "metal"
        } else {
            "cpu-reference"
        };
        if backend == "cpu-reference"
            && (!cfg!(feature = "restore-test")
                || flags.get("backend").map(String::as_str) != Some(backend)
                || (shape.hidden, shape.buckets, shape.kings) != (128, 1, 1))
            || backend != "cpu-reference" && flags.contains_key("backend")
        {
            return Err(
                "select a GPU build or the explicit 128x1x1 offline restore-test backend".into(),
            );
        }
        let steps = schedule.steps;
        if settings.threads == 0
            || val_positions == 0
            || val_positions.checked_mul(RECORD).is_none()
            || steps.batch_size.checked_mul(RECORD).is_none()
            || steps.batch_size == 0
            || steps.batches_per_superbatch == 0
            || steps
                .batch_size
                .checked_mul(steps.batches_per_superbatch)
                .and_then(|n| n.checked_mul(end))
                .is_none()
            || schedule.lr_scheduler.step == 0
            || ![schedule.lr_scheduler.start, schedule.lr_scheduler.gamma]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
            || !schedule.lr(0, end).is_finite()
            || schedule.lr(0, end) <= 0.0
        {
            return Err("invalid schedule or validation settings".into());
        }
        separate_output(Path::new(settings.output_directory), data)?;
        let (inputs, records) = prepared(data)?;
        let binding = json!({
            "campaign":campaign, "net_id":schedule.net_id,
            "backend":backend, "trainer_sha256":hash(&std::env::current_exe()?)?,
            "bullet_rev":revision("bullet_lib")?, "engine_rev":revision("braveheart-search")?,
            "bullet_seed":super::INITIAL_SEED, "optimizer":"AdamW", "tensors":shape.tensors(),
            "hidden":shape.hidden, "output_buckets":shape.buckets,"king_buckets":shape.kings,
            "qa":super::QA, "qb":super::QB, "scale":schedule.eval_scale,
            "wdl":schedule.wdl(0,1), "superbatches":end, "batches_per_superbatch":steps.batches_per_superbatch,
            "batch_size":steps.batch_size, "threads":settings.threads,"val_positions":val_positions,
            "checkpoint_every":schedule.save_rate, "lr":schedule.lr_scheduler.start,
            "lr_gamma":schedule.lr_scheduler.gamma,"lr_step":schedule.lr_scheduler.step,"prepared":inputs,
        });
        let mut run = Self {
            root: settings.output_directory.into(),
            completed: 0,
            stop,
            attempt,
            schedule: schedule.clone(),
            shape,
            binding,
            train_file: data.join("train.data"),
            records,
            parent: None,
        };
        match (flags.get("resume"), flags.get("resume-sha256")) {
            (None, None) if !finalize && attempt == 1 => {
                fs::create_dir(&run.root)?;
            }
            (Some(path), Some(pin)) => run.import(Path::new(path), pin, finalize)?,
            _ => {
                return Err("a continuation requires --resume and --resume-sha256 together".into());
            }
        }
        File::open(output_parent(&run.root)?)?.sync_all()?;
        Ok(Some(run))
    }

    fn folder(&self, sb: usize) -> String {
        format!("{}-{sb}", self.schedule.net_id)
    }
    fn current(&self) -> PathBuf {
        self.root.join(self.folder(self.completed))
    }

    fn files(&self, sb: usize) -> Vec<String> {
        let mut files: Vec<_> = STATE.into_iter().map(str::to_owned).collect();
        files.push("log.txt".into());
        for n in (self.schedule.save_rate..sb).step_by(self.schedule.save_rate) {
            files.push(format!("history/{n}.bin"));
        }
        files
    }

    fn manifest(
        &self,
        dir: &Path,
        sb: usize,
        attempt: u64,
        parent: Option<&str>,
    ) -> Result<Vec<u8>> {
        let steps = self.schedule.steps;
        self.shape.validate(dir)?;
        validate_log(
            &fs::read_to_string(dir.join("log.txt"))?,
            sb,
            steps.batches_per_superbatch,
        )?;
        let mut files = BTreeMap::new();
        for name in self.files(sb) {
            let path = dir.join(&name);
            if name.starts_with("history/")
                && path.metadata()?.len() != dir.join("raw.bin").metadata()?.len()
            {
                return Err("wrong scoring snapshot size".into());
            }
            files.insert(
                name,
                json!({"bytes":path.metadata()?.len(), "sha256":hash(&path)?}),
            );
        }
        let updates = sb * steps.batches_per_superbatch;
        let consumed = updates * steps.batch_size;
        let offset = consumed % self.records;
        let next = if sb == steps.end_superbatch {
            Value::Null
        } else {
            json!({"superbatch":sb+1, "batch":0, "record":offset,
                   "batch_sha256":next_batch(&self.train_file,offset,steps.batch_size)?,
                   "learning_rate_bits":self.schedule.lr(0,sb+1).to_bits()})
        };
        Ok(serde_json::to_vec_pretty(&json!({
            "schema":"braveheart-checkpoint/1", "binding":self.binding, "attempt":attempt,
            "parent_sha256":parent, "completed_superbatch":sb, "updates":updates,
            "positions_consumed":consumed, "next":next, "files":files
        }))?)
    }

    fn import(&mut self, src: &Path, pin: &str, finalize: bool) -> Result<()> {
        separate_output(&self.root, src)?;
        let manifest = src.join("checkpoint.json");
        if !src.symlink_metadata()?.is_dir()
            || !manifest.symlink_metadata().is_ok_and(|m| m.is_file())
        {
            return Err("expected a committed checkpoint directory".into());
        }
        let bytes = fs::read(&manifest)?;
        if hex(&Sha256::digest(&bytes)) != pin {
            return Err("checkpoint digest mismatch".into());
        }
        let doc: Value = serde_json::from_slice(&bytes)?;
        let sb = usize::try_from(
            doc["completed_superbatch"]
                .as_u64()
                .ok_or("missing superbatch")?,
        )?;
        let previous = doc["attempt"].as_u64().ok_or("missing attempt")?;
        if previous == 0
            || previous >= self.attempt
            || sb == 0
            || sb > self.stop
            || !self.schedule.should_save(sb)
            || finalize != (sb == self.stop)
        {
            return Err("invalid attempt or cursor, use finalize only at the original end".into());
        }
        let first = sb <= self.schedule.save_rate;
        if (first && (!doc["parent_sha256"].is_null() || previous != 1))
            || (!first && !digest(&doc["parent_sha256"]))
        {
            return Err("invalid checkpoint lineage".into());
        }
        // Import a closed inventory into fresh private storage. Never pass
        // attacker-controlled paths or unchecked lengths to the Bullet parser.
        let files = self.files(sb);
        let stage = self.root.join(".import");
        for name in &files {
            let path = src.join(name);
            if !path.parent().unwrap().symlink_metadata()?.is_dir()
                || !path.symlink_metadata().is_ok_and(|m| m.is_file())
            {
                return Err(format!("missing or unsafe checkpoint part {name}").into());
            }
        }
        let mut inventory: BTreeSet<_> = files.iter().map(PathBuf::from).collect();
        inventory.insert("checkpoint.json".into());
        for part in ["", OPT, "history"] {
            if part == "history" && sb <= self.schedule.save_rate {
                continue;
            }
            for entry in fs::read_dir(src.join(part))? {
                let entry = entry?;
                let relative = Path::new(part).join(entry.file_name());
                if part.is_empty()
                    && (relative == Path::new(OPT)
                        || (relative == Path::new("history") && sb > self.schedule.save_rate))
                {
                    continue;
                }
                if !inventory.remove(&relative) {
                    return Err(format!("unexpected checkpoint part {}", relative.display()).into());
                }
            }
        }
        if !inventory.is_empty() {
            return Err("incomplete checkpoint inventory".into());
        }
        fs::create_dir(&self.root)?;
        fs::create_dir(&stage)?;
        for name in files {
            let dst = stage.join(&name);
            fs::create_dir_all(dst.parent().unwrap())?;
            if doc["files"][&name]["bytes"] != src.join(&name).metadata()?.len() {
                return Err(format!("corrupt checkpoint part {name}").into());
            }
            fs::copy(src.join(&name), &dst)?;
            if doc["files"][&name]["sha256"] != hash(&dst)? {
                return Err(format!("corrupt checkpoint part {name}").into());
            }
        }
        if self.manifest(&stage, sb, previous, doc["parent_sha256"].as_str())? != bytes {
            return Err("checkpoint does not match this campaign, inputs or schedule".into());
        }
        self.completed = sb;
        self.parent = Some(pin.to_owned());
        fs::write(stage.join("checkpoint.json"), bytes)?;
        Ok(())
    }

    fn commit(&mut self, dir: &Path, sb: usize) -> Result<()> {
        if self.completed != 0 {
            let old = self.current();
            // Carry only previously committed history forward. A bit flip
            // must not acquire a new trusted digest on the next save.
            let bytes = fs::read(old.join("checkpoint.json"))?;
            if Some(hex(&Sha256::digest(&bytes))) != self.parent {
                return Err("prior checkpoint digest changed".into());
            }
            let previous: Value = serde_json::from_slice(&bytes)?;
            let verified = |name: &str| -> Result<PathBuf> {
                let path = old.join(name);
                if hash(&path)? != previous["files"][name]["sha256"] {
                    return Err(format!("previous checkpoint part changed: {name}").into());
                }
                Ok(path)
            };
            fs::create_dir(dir.join("history"))?;
            for n in (self.schedule.save_rate..sb).step_by(self.schedule.save_rate) {
                let from = if n == self.completed {
                    verified("raw.bin")?
                } else {
                    verified(&format!("history/{n}.bin"))?
                };
                // Hard links are internal to this private, append-only attempt.
                fs::hard_link(from, dir.join(format!("history/{n}.bin")))?;
            }
            let mut history = fs::read(verified("log.txt")?)?;
            history.extend(fs::read(dir.join("log.txt"))?);
            fs::write(dir.join("log.txt"), history)?;
        }
        let bytes = self.manifest(dir, sb, self.attempt, self.parent.as_deref())?;
        let pin = hex(&Sha256::digest(&bytes));
        File::create_new(dir.join("checkpoint.json"))?.write_all(&bytes)?;
        self.publish(dir, sb)?;
        self.completed = sb;
        self.parent = Some(pin.clone());
        println!("checkpoint committed superbatch={sb} sha256={pin}");
        Ok(())
    }

    fn publish(&self, dir: &Path, sb: usize) -> Result<()> {
        // Only the final directory is discoverable as a committed save.
        for name in self.files(sb) {
            File::open(dir.join(name))?.sync_all()?;
        }
        File::open(dir.join(OPT))?.sync_all()?;
        if sb > self.schedule.save_rate {
            File::open(dir.join("history"))?.sync_all()?;
        }
        File::open(dir.join("checkpoint.json"))?.sync_all()?;
        File::open(dir)?.sync_all()?;
        fs::rename(dir, self.root.join(self.folder(sb)))?;
        File::open(&self.root)?.sync_all()?;
        Ok(())
    }

    pub fn run<I, O>(
        &mut self,
        trainer: &mut ValueTrainer<AdamWOptimiser, I, O>,
        settings: &LocalSettings<'_>,
        loader: &DirectSequentialDataLoader,
        fens: &str,
    ) -> Result<Option<Vec<f32>>>
    where
        I: SparseInputType<RequiredDataType = ChessBoard>,
        O: OutputBuckets<ChessBoard>,
    {
        if hex(&Sha256::digest(fens.as_bytes())) != self.binding["prepared"]["check_fens_sha256"] {
            return Err("held-out checks changed before training".into());
        }
        let scratch = self.root.join(".pending");
        fs::create_dir(&scratch)?;
        let as_str = |path: &Path| path.to_string_lossy().into_owned();
        let loaded = scratch.join("loaded");
        if self.completed != 0 {
            let current = self.root.join(".import");
            if self.completed < self.stop {
                let doc: Value =
                    serde_json::from_slice(&fs::read(current.join("checkpoint.json"))?)?;
                let steps = self.schedule.steps;
                check_reader(
                    loader,
                    self.completed * steps.batches_per_superbatch * steps.batch_size,
                    steps.batch_size,
                    &doc["next"]["batch_sha256"],
                )?;
            }
            trainer
                .optimiser
                .load_from_checkpoint(&as_str(&current.join(OPT)))
                .map_err(|e| format!("loading optimizer: {e:?}"))?;
            trainer.save_to_checkpoint(&as_str(&loaded));
            for name in STATE {
                if hash(&loaded.join(name))? != hash(&current.join(name))? {
                    return Err(format!("Bullet failed to round-trip {name}").into());
                }
            }
            self.publish(&current, self.completed)?;
            println!(
                "verified load superbatch={} sha256={}",
                self.completed,
                self.parent.as_deref().unwrap()
            );
        }
        #[cfg(feature = "restore-test")]
        let mut reference = if self.binding["backend"] == "cpu-reference" {
            if self.completed == 0 {
                trainer.save_to_checkpoint(&as_str(&loaded));
            }
            Some(super::reference::Reference::load(
                &loaded, self.shape, &self.root,
            )?)
        } else {
            None
        };
        let managed = std::env::var_os("BRAVEHEART_MANAGED_BACKEND");
        if let Some(expected) = managed.as_ref() {
            let steps = self.schedule.steps;
            if expected.to_str() != self.binding["backend"].as_str()
                || !matches!(expected.to_str(), Some("cuda" | "cpu-reference"))
                || self.schedule.save_rate != 4
                || self.stop != 12
                || steps.end_superbatch != 12
                || steps.batches_per_superbatch != 3
                || steps.batch_size != 8
                || !matches!(self.completed, 0 | 8)
                || std::env::var_os("BRAVEHEART_TRANSFER_ACK").is_some()
            {
                return Err("unsupported managed backend or schedule".into());
            }
        }
        // Keep optimizer state live across the handoff. Both the uninterrupted
        // reference and a fresh restore execute the exact same first update.
        while self.completed < self.stop {
            let mut part = self.schedule.clone();
            part.steps.start_superbatch = self.completed + 1;
            let sb = (self.completed.saturating_add(part.save_rate)).min(self.stop);
            part.steps.end_superbatch = sb;
            let dir = scratch.join(self.folder(sb));
            let mut execute =
                |schedule: &Schedule, base: &Path, batch: Option<usize>| -> Result<()> {
                    let local = LocalSettings {
                        output_directory: base.to_str().ok_or("invalid output path")?,
                        ..*settings
                    };
                    let segment = Segment {
                        loader: loader.clone(),
                        batch,
                    };
                    if batch == Some(0) {
                        // Check the actual rebased reader on both attempts,
                        // before consuming a single gradient from it.
                        let bytes = fs::read(self.current().join("checkpoint.json"))?;
                        let state: Value = serde_json::from_slice(&bytes)?;
                        check_reader(
                            &segment,
                            schedule.steps.start_batch() * schedule.steps.batch_size,
                            schedule.steps.batch_size,
                            &state["next"]["batch_sha256"],
                        )?;
                    }
                    #[cfg(feature = "restore-test")]
                    if let Some(cpu) = reference.as_mut() {
                        let path = base.join(self.folder(schedule.steps.end_superbatch));
                        cpu.advance(
                            schedule,
                            &segment,
                            batch.unwrap_or(0),
                            &path,
                            &mut trainer.optimiser,
                        )?;
                        trainer.save_to_checkpoint(&as_str(&path));
                        return Ok(());
                    }
                    trainer.run(schedule, &local, &segment);
                    Ok(())
                };
            if managed.is_some() && self.completed == 8 {
                let mut single = part.clone();
                single.steps.end_superbatch = 9;
                single.steps.batches_per_superbatch = 1;
                let mut loss = [0f32; 3];
                for (batch, value) in loss.iter_mut().enumerate() {
                    let base = scratch.join(format!("batch-{batch}"));
                    fs::create_dir(&base)?;
                    execute(&single, &base, Some(batch))?;
                    let path = base.join(self.folder(9));
                    let log = fs::read_to_string(path.join("log.txt"))?;
                    *value = log
                        .strip_prefix("9,0,")
                        .ok_or("missing first update loss")?
                        .trim_end()
                        .parse()?;
                    if !value.is_finite() {
                        return Err("invalid update loss".into());
                    }
                    if batch == 0 {
                        self.shape.validate(&path)?;
                        fs::rename(path, self.root.join("next"))?;
                        handoff()?;
                    }
                }
                part.steps.start_superbatch = 10;
                execute(&part, &scratch, None)?;
                let tail = fs::read_to_string(dir.join("log.txt"))?;
                fs::write(
                    dir.join("log.txt"),
                    format!("9,0,{}\n9,2,{}\n{tail}", loss[0], (loss[1] + loss[2]) / 2.0),
                )?;
            } else {
                execute(&part, &scratch, None)?;
            }
            self.commit(&dir, sb)?;
        }
        if self.completed < self.schedule.steps.end_superbatch {
            return Ok(None);
        }
        let mut scores = Vec::new();
        for fen in fens.lines().filter(|s| !s.is_empty()) {
            #[cfg(feature = "restore-test")]
            if let Some(cpu) = reference.as_ref() {
                scores.push(cpu.predict(&super::record(fen)?) * self.schedule.eval_scale);
                continue;
            }
            scores.push(trainer.eval(&format!("{fen} | 0 | 0.5")) * self.schedule.eval_scale);
        }
        Ok(Some(scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_requires_the_complete_wrapped_batch_in_order() {
        #[derive(Clone)]
        struct Chunks;
        impl DataReader<ChessBoard> for Chunks {
            fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, skip: usize, mut f: F) {
                assert_eq!(skip, 192);
                if !f(&[ChessBoard::default()]) {
                    f(&[
                        ChessBoard {
                            score: 42,
                            ..Default::default()
                        },
                        ChessBoard::default(),
                    ]);
                }
            }
        }
        let batch = [
            ChessBoard::default(),
            ChessBoard {
                score: 42,
                ..Default::default()
            },
        ];
        let hash = |b: &[ChessBoard]| json!(hex(&Sha256::digest(ChessBoard::as_bytes_slice(b))));
        check_reader(&Chunks, 192, 2, &hash(&batch)).unwrap();
        assert!(check_reader(&Chunks, 192, 2, &hash(&[batch[1], batch[0]])).is_err());
        assert!(check_reader(&Chunks, 192, 4, &hash(&[batch[0], batch[1], batch[0]])).is_err());
    }

    #[test]
    fn output_cannot_be_nested_in_an_input() {
        assert!(separate_output(Path::new("src/fresh"), Path::new("src")).is_err());
        assert!(separate_output(Path::new("src/../src/fresh"), Path::new("src")).is_err());
        separate_output(Path::new("fresh"), Path::new("src")).unwrap();
    }

    #[test]
    fn loss_history_includes_batch_zero_every_32_and_last_once() {
        for (count, batches) in [
            (1, vec![0]),
            (32, vec![0, 31]),
            (33, vec![0, 32]),
            (66, vec![0, 32, 64, 65]),
        ] {
            let mut log = String::new();
            for sb in [1, 2] {
                for batch in &batches {
                    log.push_str(&format!("{sb},{batch},0.125\n"));
                }
            }
            validate_log(&log, 2, count).unwrap();
            assert!(validate_log(&log, 3, count).is_err());
            assert!(validate_log(&log, 1, count).is_err());
            assert!(validate_log(&log.replace("0.125", "NaN"), 2, count).is_err());
        }
    }

    #[test]
    fn checkpoint_shapes_include_the_unmerged_king_factorizer() {
        for kings in [1, 4] {
            for buckets in [1, 8] {
                let shape = Shape {
                    hidden: 128,
                    buckets,
                    kings,
                };
                let inventory = shape.tensors();
                assert_eq!(inventory.contains_key("l0f"), kings > 1);
                let extra = if kings > 1 { 768 * 128 } else { 0 };
                assert_eq!(
                    inventory.values().sum::<usize>(),
                    super::super::params(128, buckets, kings) + extra
                );
            }
        }
    }

    #[test]
    fn one_bullet_revision_and_one_engine_revision() {
        assert_eq!(
            revision("bullet_lib").unwrap(),
            revision("bullet-trainer").unwrap()
        );
        assert_eq!(
            revision("braveheart-core").unwrap(),
            revision("braveheart-search").unwrap()
        );
        assert!(revision("missing-package").is_err());
    }

    #[test]
    fn component_names_stay_in_the_attempt() {
        for invalid in ["", ".", "..", "../other", "/a", "a/b", "net\n", "net\\b"] {
            assert!(!safe_name(invalid));
        }
        assert!(safe_name("net12-l050-r1"));
    }
}
