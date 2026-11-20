//! Replays invocation files in one process, as the app's `:import` process calls Cast: the
//! library stays loaded, so a profile's model is loaded once and kept warm. For measuring
//! `en-speaker-ranker-v1` on a phone.
//!
//!     ranker_replay STORE INVOCATION.json...
//!
//! For each invocation it writes the events next to it (`<file>.events.ndjson`) and prints one
//! line: the file, the milliseconds, the terminal event and its output references. At the end it
//! prints the process's peak resident memory (`VmHWM`, Linux and Android only).

use std::io::Write;
use std::time::Instant;
use whisperbook_cast::{execute, ExecutionContext, Invocation};

fn vm_hwm() -> Option<String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .map(|l| l.split_whitespace().skip(1).collect::<Vec<_>>().join(" "))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: ranker_replay STORE INVOCATION.json...");
        std::process::exit(2);
    }
    let store = &args[0];
    let started = Instant::now();
    for file in &args[1..] {
        let invocation: Invocation = match std::fs::read(file)
            .map_err(|e| e.to_string())
            .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        {
            Ok(i) => i,
            Err(e) => {
                println!("{file}\terror\t{e}");
                continue;
            }
        };
        let t = Instant::now();
        let events = match ExecutionContext::new(store, invocation.request.input_artifacts.clone())
        {
            Ok(context) => execute(&invocation, &context),
            Err(e) => {
                println!("{file}\terror\t{}", e.message);
                continue;
            }
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut out) = std::fs::File::create(format!("{file}.events.ndjson")) {
            for e in &events {
                let _ = serde_json::to_writer(&mut out, e);
                let _ = writeln!(out);
            }
        }
        let last = events
            .last()
            .map(|e| serde_json::to_value(e).unwrap_or_default())
            .unwrap_or_default();
        let status = if last.get("result").is_some() {
            "completed"
        } else {
            "failed"
        };
        let outputs: Vec<String> = last["result"]["output_refs"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|r| {
                        format!(
                            "{}:{}",
                            r["schema_id"].as_str().unwrap_or(""),
                            r["sha256"].as_str().unwrap_or("")
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        println!(
            "{file}\t{ms:.1} ms\t{status}\t{}\t{}",
            outputs.join(","),
            last["error"]
        );
    }
    println!(
        "total {:.1} s, VmHWM {}",
        started.elapsed().as_secs_f64(),
        vm_hwm().unwrap_or_else(|| "n/a".into())
    );
}
