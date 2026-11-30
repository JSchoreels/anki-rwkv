#![allow(dead_code, unused_imports, unused_variables)]
// Copyright: Anki Software, LLC and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! The session inputs (SM179) in the primary engine's feature builder and
//! model, on the synthetic parity vectors of `session_inputs.rs` (no dataset
//! row): the training code's values at input indices 24..30, every other
//! input unchanged, the first layer's width as the model's switch, and the
//! released models untouched.

use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;

use super::architecture::MODEL_PATH;
const SESSION_FEATURES: usize = 6;
use super::*;

const DAY_MILLIS: i64 = 86_400_000;

/// Answered review inputs of a synthetic history, as the fork builds them:
/// intervals from the card's previous show, day from the show time.
fn history(reviews: &[(i64, i64, i64, u8)]) -> Vec<ReviewInput> {
    let mut previous_show = HashMap::new();
    reviews
        .iter()
        .map(|&(card_id, show, duration, rating)| {
            let previous = previous_show.insert(card_id, show);
            let day = show.div_euclid(DAY_MILLIS);
            ReviewInput {
                card_id,
                note_id: Some(card_id / 2 + 1),
                deck_id: Some(1 + card_id % 3),
                preset_id: Some(1),
                is_query: false,
                ease: Some(rating),
                duration_millis: Some(duration),
                card_type: Some(if previous.is_some() { 2 } else { 0 }),
                day_offset: Some(day),
                current_elapsed_days: Some(
                    previous.map_or(-1, |previous| day - previous.div_euclid(DAY_MILLIS)),
                ),
                current_elapsed_seconds: Some(
                    previous.map_or(-1, |previous| ((show - previous) / 1000).max(0)),
                ),
                target_retentions: [Some(0.9); 4],
                enforce_grade_order: true,
            }
        })
        .collect()
}

fn query_of(input: &ReviewInput) -> ReviewInput {
    let mut query = input.clone();
    query.is_query = true;
    query.ease = None;
    query.duration_millis = None;
    query
}

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(MODEL_PATH)
}

fn engine(weights: WeightMap) -> RwkvInference {
    RwkvInference::from_model(
        SrsModel::from_weights(weights).unwrap(),
        0.9,
        36_500,
        StatePrecision::F32,
    )
}

// ---------------------------------------------------------------------------
// Timing (ignored): `--ignored --nocapture rwkv_session_inputs_bench`.

#[cfg(windows)]
fn process_cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(
            process: isize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let mut times = [FileTime::default(); 4];
    unsafe {
        let [creation, exit, kernel, user] = &mut times;
        GetProcessTimes(GetCurrentProcess(), creation, exit, kernel, user);
    }
    let seconds =
        |time: FileTime| ((u64::from(time.high) << 32) | u64::from(time.low)) as f64 / 1e7;
    seconds(times[2]) + seconds(times[3])
}

#[cfg(not(windows))]
fn process_cpu_seconds() -> f64 {
    f64::NAN
}

/// A synthetic collection: `cards` cards, `reviews` reviews in sessions of
/// about 100 reviews (8 to 40 s apart, a 2 to 20 hour break between
/// sessions), random ratings and durations; a fixed seed.
fn synthetic_collection(cards: i64, reviews: usize) -> Vec<(i64, i64, i64, u8)> {
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move |bound: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % bound
    };
    let mut answer = 1_700_000_000_000_i64;
    (0..reviews)
        .map(|_| {
            let gap = if next(100) == 0 {
                7_200_000 + next(64_800_000) as i64
            } else {
                8_000 + next(32_000) as i64
            };
            let show = answer + gap;
            let duration = 1_000 + next(20_000) as i64;
            answer = show + duration;
            let rating = [1, 2, 3, 3, 3, 3, 3, 4][next(8) as usize];
            (1 + next(cards as u64) as i64, show, duration, rating)
        })
        .collect()
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Feature-builder time per review (one query row, one update row and the
/// store, as a replay with predictions does) without and with session
/// inputs, then the bulk replay (single thread unless RAYON_NUM_THREADS says
/// otherwise) of the primary engine's checkpoint and of its session-width
/// copy. Wall and process CPU time; alternating order, medians.
#[test]
#[ignore]
fn rwkv_session_inputs_bench() {
    let reviews = env_usize("ANKI_RWKV_SESSION_BENCH_REVIEWS", 1_000_000);
    let cards = env_usize("ANKI_RWKV_SESSION_BENCH_CARDS", 20_000) as i64;
    let replay = env_usize("ANKI_RWKV_SESSION_BENCH_REPLAY", 20_000);
    let samples = env_usize("ANKI_RWKV_SESSION_BENCH_SAMPLES", 5);
    let inputs = history(&synthetic_collection(cards, reviews));
    let queries: Vec<_> = inputs.iter().map(query_of).collect();
    let mut results: HashMap<&str, Vec<(f64, f64)>> = HashMap::new();
    for sample in 0..samples {
        let order = if sample % 2 == 0 {
            [false]
        } else {
            [false]
        };
        for session_inputs in order {
            let mut features = FeatureState::default();
            let mut sink = 0.0_f32;
            let (wall, cpu) = (std::time::Instant::now(), process_cpu_seconds());
            for (input, query) in inputs.iter().zip(&queries) {
                sink += features.features_for(query)[2];
                sink += features.features_for(input)[2];
                features.store_review(input);
            }
            let elapsed = (
                wall.elapsed().as_secs_f64() * 1e9 / reviews as f64,
                (process_cpu_seconds() - cpu) * 1e9 / reviews as f64,
            );
            assert!(sink.is_finite());
            results
                .entry(if session_inputs {
                    "features_session"
                } else {
                    "features_plain"
                })
                .or_default()
                .push(elapsed);
        }
    }
    let release_weights = WeightMap::load(&model_path()).unwrap();
    let session_weights = WeightMap::load(&model_path()).unwrap();
    for sample in 0..samples.min(3) {
        let order = if sample % 2 == 0 {
            [false]
        } else {
            [false]
        };
        for session_inputs in order {
            let weights = if session_inputs {
                &session_weights
            } else {
                &release_weights
            };
            let mut runtime = engine(WeightMap {
                tensors: weights
                    .tensors
                    .iter()
                    .map(|(name, tensor)| {
                        (
                            name.clone(),
                            Tensor {
                                shape: tensor.shape.clone(),
                                values: tensor.values.clone(),
                            },
                        )
                    })
                    .collect(),
                packed_linears: HashMap::new(),
            });
            let (wall, cpu) = (std::time::Instant::now(), process_cpu_seconds());
            runtime
                .warm_up_reviews(inputs[..replay].to_vec(), true)
                .unwrap();
            results
                .entry(if session_inputs {
                    "replay_session"
                } else {
                    "replay_plain"
                })
                .or_default()
                .push((
                    wall.elapsed().as_secs_f64() * 1e9 / replay as f64,
                    (process_cpu_seconds() - cpu) * 1e9 / replay as f64,
                ));
        }
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    println!("reviews={reviews} cards={cards} replay={replay} samples={samples}");
    for name in [
        "features_plain",
        "features_session",
        "replay_plain",
        "replay_session",
    ] {
        let Some(values) = results.get(name) else {
            continue;
        };
        let mut wall: Vec<_> = values.iter().map(|value| value.0).collect();
        let mut cpu: Vec<_> = values.iter().map(|value| value.1).collect();
        let spread = wall.iter().cloned().fold(f64::MIN, f64::max)
            / wall.iter().cloned().fold(f64::MAX, f64::min)
            - 1.0;
        println!(
            "{name}: wall_ns_per_review={:.1} cpu_ns_per_review={:.1} wall_spread={:.3}",
            median(&mut wall),
            median(&mut cpu),
            spread
        );
    }
}
