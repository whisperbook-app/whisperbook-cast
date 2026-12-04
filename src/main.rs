use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
use std::cell::RefCell;
use std::io::{self, Read, Write};
use whisperbook_cast::{
    describe, execute, neural_configuration, refusal, Error, Event, ExecutionContext, Invocation,
};
const MAX_INVOCATION_BYTES: usize = 4 * 1024 * 1024;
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
    let mut bytes = vec![];
    io::stdin()
        .take(MAX_INVOCATION_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let events = answer_bytes(bytes, &args[2])?;
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for event in events {
        serde_json::to_writer(&mut out, &event)?;
        writeln!(out)?;
    }
    Ok(())
}
/// Validates framing (4 MiB limit and strict UTF-8) before decoding an invocation.
fn answer_bytes(bytes: Vec<u8>, store: &str) -> Result<Vec<Event>, Box<dyn std::error::Error>> {
    if bytes.len() > MAX_INVOCATION_BYTES {
        let error = Error::new("limit_exceeded", "invocation exceeds 4 MiB limit");
        let prefix = match std::str::from_utf8(&bytes) {
            Ok(s) => s,
            Err(e) => std::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap_or(""),
        };
        return match scan_ids(prefix) {
            Some((execution, attempt)) => Ok(refusal(&execution, &attempt, error)),
            None => Err(format!("{error}; no execution_id and attempt_id to answer").into()),
        };
    }
    let input = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => {
            let valid_up_to = e.utf8_error().valid_up_to();
            let error = Error::new(
                "invalid_input",
                format!("invocation is not valid UTF-8: {}", e.utf8_error()),
            );
            let prefix = std::str::from_utf8(&e.as_bytes()[..valid_up_to]).unwrap_or("");
            return match scan_ids(prefix) {
                Some((execution, attempt)) => Ok(refusal(&execution, &attempt, error)),
                None => Err(format!("{error}; no execution_id and attempt_id to answer").into()),
            };
        }
    };
    answer(&input, store)
}
/// Every request that is readable far enough to carry an execution and an attempt id is
/// answered with events ending in one terminal event: a request that does not decode, one
/// over the size limit, a store that cannot be opened and a grant this adapter cannot
/// read are all `failed`. Only input without ids has nobody to answer, and ends the process.
fn answer(input: &str, store: &str) -> Result<Vec<Event>, Box<dyn std::error::Error>> {
    let decoded = serde_json::from_str::<Invocation>(input)
        .map_err(|e| Error::new("invalid_request", format!("invalid invocation: {e}")));
    let invocation = match decoded {
        Ok(invocation) => invocation,
        Err(error) => {
            return match scan_ids(input) {
                Some((execution, attempt)) => Ok(refusal(&execution, &attempt, error)),
                None => Err(format!("{error}; no execution_id and attempt_id to answer").into()),
            }
        }
    };
    Ok(
        match ExecutionContext::new(store, invocation.request.input_artifacts.clone()) {
            Ok(context) => execute(&invocation, &context),
            Err(error) => refusal(&invocation.execution_id, &invocation.attempt_id, error),
        },
    )
}
/// The two ids of an invocation that did not decode, read without decoding the rest. The
/// text may be truncated or malformed after them.
fn scan_ids(input: &str) -> Option<(String, String)> {
    type Found = RefCell<(Option<String>, Option<String>)>;
    struct Ids<'a>(&'a Found);
    impl<'de> Visitor<'de> for Ids<'_> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("an invocation object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            while let Some(key) = map.next_key::<String>()? {
                match key.as_str() {
                    "execution_id" => self.0.borrow_mut().0 = Some(map.next_value()?),
                    "attempt_id" => self.0.borrow_mut().1 = Some(map.next_value()?),
                    _ => {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                let found = self.0.borrow();
                if found.0.is_some() && found.1.is_some() {
                    break;
                }
            }
            Ok(())
        }
    }
    let found: Found = RefCell::new((None, None));
    let mut de = serde_json::Deserializer::from_str(input);
    // The outcome is irrelevant: whatever was captured before a failure is still the ids.
    let _ = de.deserialize_map(Ids(&found));
    match found.into_inner() {
        (Some(execution), Some(attempt)) => Some((execution, attempt)),
        _ => None,
    }
}
