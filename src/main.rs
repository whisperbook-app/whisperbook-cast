use std::io::{self, Read};
use whisperbook_wire::DEFAULT_MAX_JSON_BYTES;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["neural-config"] {
        match serde_json::to_string(&whisperbook_cast::neural_configuration()) {
            Ok(json) => {
                println!("{json}");
                return;
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        }
    }
    let code = whisperbook_wire::run_cli(
        &args,
        io::stdin().take((DEFAULT_MAX_JSON_BYTES + 1) as u64),
        io::stdout(),
        io::stderr(),
        || Ok(whisperbook_cast::describe()),
        whisperbook_cast::handle_execution,
    );
    std::process::exit(code);
}
