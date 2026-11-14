use std::io::{self, Read, Write};
use whisperbook_cast::{describe, execute, neural_configuration, ExecutionContext, Invocation};
fn main() {
    if let Err(e) = main_result() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
fn main_result() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["neural-config"] {
        println!("{}", serde_json::to_string(&neural_configuration())?);
        return Ok(());
    }
    if args == ["describe"] {
        println!("{}", serde_json::to_string(&describe())?);
        return Ok(());
    }
    if args.len() != 3 || args[0] != "execute" || args[1] != "--store" {
        return Err(
            "usage: whisperbook-cast describe | neural-config | execute --store PATH".into(),
        );
    }
    let mut input = String::new();
    io::stdin()
        .take(4 * 1024 * 1024 + 1)
        .read_to_string(&mut input)?;
    if input.len() > 4 * 1024 * 1024 {
        return Err("invocation exceeds 4 MiB limit".into());
    }
    let invocation: Invocation = serde_json::from_str(&input)?;
    let context = ExecutionContext::new(&args[2], invocation.request.input_artifacts.clone())?;
    let events = execute(&invocation, &context);
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for event in events {
        serde_json::to_writer(&mut out, &event)?;
        writeln!(out)?;
    }
    Ok(())
}
